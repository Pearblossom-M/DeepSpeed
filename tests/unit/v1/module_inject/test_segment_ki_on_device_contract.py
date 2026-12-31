# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
"""On-device native kernel, refresh, and CUDA graph contracts for segment KI."""

import copy

import pytest
import torch

import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.module_inject.layers import LinearAllreduce
from deepspeed.module_inject.segment_ki import (RolloutInvalidatedError, install_decode_attention, install_lm_head,
                                                segki_backend_generation, segki_capture, segki_graph_valid,
                                                segki_refresh, segki_replay)
from deepspeed.ops.module_inject import FusedGLUBuilder, get_fused_glu_op
from deepspeed.utils.static_cache import DeepSpeedStaticCache
from unit.common import DistributedTest
from unit.util import torch_assert_close

DEV = get_accelerator().device_name()
pytestmark = pytest.mark.skipif(
    FusedGLUBuilder is None or FusedGLUBuilder.__name__ == "NotImplementedBuilder" or DEV != "cuda",
    reason="requires a CUDA accelerator with FusedGLUBuilder",
)


class _NativeOpSpy:
    """Pass-through to the real native op that counts which entry points run."""

    def __init__(self, op):
        self._op = op
        self._counts = {}
        self.linear_rows = []

    def __getattr__(self, name):
        return getattr(self._op, name)

    def count(self, name):
        return self._counts.get(name, 0)

    def decode_attn(self, *args, **kwargs):
        self._counts["decode_attn"] = self.count("decode_attn") + 1
        self.decode_nargs = len(args) + len(kwargs)
        return self._op.decode_attn(*args, **kwargs)

    def grouped_linear(self, x, weights, glu_epilogue, *args, **kwargs):
        self._counts["grouped_linear"] = self.count("grouped_linear") + 1
        self.linear_rows.append((x.reshape(-1, weights[0].size(1)).shape[0], weights[0].size(0)))
        return self._op.grouped_linear(x, weights, glu_epilogue, *args, **kwargs)

    def refresh_weights(self):
        self._counts["refresh_weights"] = self.count("refresh_weights") + 1
        return self._op.refresh_weights()


def _attention_setup():
    m5 = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    cfg = Qwen3_5TextConfig(vocab_size=256,
                            hidden_size=256,
                            intermediate_size=512,
                            num_attention_heads=4,
                            num_key_value_heads=2,
                            head_dim=64,
                            layer_types=["full_attention"],
                            num_hidden_layers=1)
    cfg._attn_implementation = "eager"
    rotary = m5.Qwen3_5TextRotaryEmbedding(config=cfg)
    max_len = 32
    full_cos, full_sin = rotary(torch.zeros(1, max_len, dtype=torch.bfloat16, device=DEV),
                                torch.arange(max_len, device=DEV)[None, :])
    cos_t = full_cos[0].float().contiguous()
    sin_t = full_sin[0].float().contiguous()
    return m5, cfg, rotary, cos_t, sin_t


def _pos_emb(rotary, cfg, batch, pos):
    ids = torch.full((batch, 1), pos, dtype=torch.long, device=DEV)
    return rotary(torch.zeros(batch, 1, cfg.hidden_size, device=DEV, dtype=torch.bfloat16), ids)


def _mask(batch, max_len, pos):
    mask = torch.full((batch, 1, 1, max_len), -1e4, dtype=torch.float32, device=DEV)
    mask[..., :pos + 1] = 0.0
    return mask


def _static_cache(cfg, write_pos, batch_size, max_len):
    cache = DeepSpeedStaticCache(cfg, batch_size=batch_size, max_cache_len=max_len, device=DEV, dtype=torch.bfloat16)
    cache.set_write_position(write_pos)
    return cache


def _restore_kv(caches, keys, values):
    for cache in caches:
        cache.layers[0].keys.copy_(keys)
        cache.layers[0].values.copy_(values)


@pytest.mark.parametrize("shape", [
    (16, 4, 128, 128),
    (32, 8, 128, 128),
    (16, 2, 64, 64),
    (24, 4, 128, 256),
])
def test_gdn_recurrent_step_matches_fla_public_api(shape):
    """Native in-place GDN step matches FLA's public recurrent op on output and state."""
    fla = pytest.importorskip("fla.ops.gated_delta_rule", reason="fla-core is required for the FLA reference oracle")
    fused_recurrent = fla.fused_recurrent_gated_delta_rule
    op = get_fused_glu_op()
    assert hasattr(op, "gdn_recurrent_step")

    b_sz, heads, k_dim, v_dim = shape
    torch.manual_seed(1234)
    initial = torch.randn(b_sz, heads, k_dim, v_dim, dtype=torch.float32, device=DEV) * 0.2
    native_state = initial.clone()
    ref_state = initial.clone()
    native_calls = 0

    with torch.no_grad():
        for step in range(4):
            q = torch.randn(b_sz, 1, heads, k_dim, dtype=torch.bfloat16, device=DEV)
            k = torch.randn(b_sz, 1, heads, k_dim, dtype=torch.bfloat16, device=DEV)
            v = torch.randn(b_sz, 1, heads, v_dim, dtype=torch.bfloat16, device=DEV)
            g = (-torch.rand(b_sz, 1, heads, dtype=torch.float32, device=DEV) * 0.2 - 0.05).to(torch.bfloat16)
            beta = torch.rand(b_sz, 1, heads, dtype=torch.float32, device=DEV).sigmoid().to(torch.bfloat16)

            ref_out, ref_state = fused_recurrent(q,
                                                 k,
                                                 v,
                                                 g=g,
                                                 beta=beta,
                                                 initial_state=ref_state,
                                                 output_final_state=True,
                                                 use_qk_l2norm_in_kernel=True)
            native_out = torch.empty(b_sz, heads, v_dim, dtype=torch.bfloat16, device=DEV)
            op.gdn_recurrent_step(q[:, 0].contiguous(), k[:, 0].contiguous(), v[:, 0].contiguous(),
                                  g[:, 0].contiguous(), beta[:, 0].contiguous(), native_state, native_out)
            native_calls += 1

            torch_assert_close(native_out.float(), ref_out[:, 0].float(), atol=1e-2, rtol=1e-2)
            torch_assert_close(native_state, ref_state.float(), atol=1e-4, rtol=1e-4)
            if step == 0:
                zero_init_out, _ = fused_recurrent(q,
                                                   k,
                                                   v,
                                                   g=g,
                                                   beta=beta,
                                                   initial_state=torch.zeros_like(initial),
                                                   output_final_state=True,
                                                   use_qk_l2norm_in_kernel=True)
                # The tolerance must reject ignoring the non-zero initial state.
                assert not torch.allclose(native_out.float(), zero_init_out[:, 0].float(), atol=1e-2, rtol=1e-2)

    assert native_calls == 4
    assert not torch.allclose(native_state, initial)


@pytest.mark.parametrize("mode", ["full_qk", "q_only", "disabled_fusion"])
def test_qk_norm_refresh_native_decode_and_graph_modes(mode):
    """Full-QK, Q-only, and disabled-fusion native decode/graph refresh match fresh injection."""
    m5, cfg, rotary, cos_t, sin_t = _attention_setup()
    op = get_fused_glu_op()
    accelerator = get_accelerator()
    max_len, prompt_len, batch = 32, 8, 2

    torch.manual_seed(7)
    ref_attn = m5.Qwen3_5Attention(cfg, layer_idx=0).to(DEV, dtype=torch.bfloat16).eval()
    inj_attn = copy.deepcopy(ref_attn)
    fresh_attn = copy.deepcopy(ref_attn)

    tables = mode != "disabled_fusion"
    write_pos = torch.zeros((), dtype=torch.int64, device=DEV)
    caches = [_static_cache(cfg, write_pos, batch, max_len) for _ in range(3)]

    spy = _NativeOpSpy(op)
    assert install_decode_attention(inj_attn,
                                    write_pos,
                                    spy,
                                    cos_table=cos_t if tables else None,
                                    sin_table=sin_t if tables else None) == 1
    assert install_decode_attention(fresh_attn,
                                    write_pos,
                                    op,
                                    cos_table=cos_t if tables else None,
                                    sin_table=sin_t if tables else None) == 1
    if mode == "q_only":
        # Q-only fusion disables K-side normalization while keeping Q normalization fused.
        inj_attn._ki_k_norm_w = None
        fresh_attn._ki_k_norm_w = None

    x_prompt = torch.randn(batch, prompt_len, cfg.hidden_size, device=DEV, dtype=torch.bfloat16)
    pe_prompt = rotary(x_prompt, torch.arange(prompt_len, device=DEV)[None, :].expand(batch, -1))
    with torch.no_grad():
        ref_attn(x_prompt, attention_mask=None, position_embeddings=pe_prompt, cache=caches[0])
        inj_attn(x_prompt, attention_mask=None, position_embeddings=pe_prompt, cache=caches[1])
        fresh_attn(x_prompt, attention_mask=None, position_embeddings=pe_prompt, cache=caches[2])
    saved_keys = caches[0].layers[0].keys.clone()
    saved_values = caches[0].layers[0].values.clone()

    keep_alive = []
    try:
        x_dec = torch.randn(batch, 1, cfg.hidden_size, device=DEV, dtype=torch.bfloat16)
        pe_dec = _pos_emb(rotary, cfg, batch, prompt_len)
        mask = _mask(batch, max_len, prompt_len)
        write_pos.fill_(prompt_len)
        with torch.no_grad():
            _restore_kv(caches, saved_keys, saved_values)
            y_ref, _ = ref_attn(x_dec, attention_mask=mask, position_embeddings=pe_dec, cache=caches[0])
            _restore_kv(caches, saved_keys, saved_values)
            y_inj, _ = inj_attn(x_dec, attention_mask=mask, position_embeddings=pe_dec, cache=caches[1])
            _restore_kv(caches, saved_keys, saved_values)
            y_fresh, _ = fresh_attn(x_dec, attention_mask=mask, position_embeddings=pe_dec, cache=caches[2])
        assert spy.count("decode_attn") > 0, "native decode_attn was not selected"
        assert spy.count("grouped_linear") > 0, "native grouped_linear projections were not selected"
        # The unfused 9-arg overload drops the output gate on master, so disabled-fusion only pins refresh parity.
        if mode in ("full_qk", "q_only"):
            torch_assert_close(y_inj.float(), y_ref.float(), atol=1e-2, rtol=1e-2)
        torch_assert_close(y_inj.float(), y_fresh.float(), atol=1e-3, rtol=1e-3)
        # Fused overload takes 9 positional tensors + 9 kwargs; unfused overload takes 9 positional tensors.
        expected_nargs = 9 if mode == "disabled_fusion" else 18
        assert spy.decode_nargs == expected_nargs

        x_static = x_dec.clone()
        with torch.no_grad():
            _restore_kv(caches, saved_keys, saved_values)
            for _ in range(3):
                inj_attn(x_static, attention_mask=None, position_embeddings=pe_dec, cache=caches[1])
            accelerator.synchronize()
            _restore_kv(caches, saved_keys, saved_values)
            with segki_capture(inj_attn, accelerator) as tracked:
                inj_attn(x_static, attention_mask=None, position_embeddings=pe_dec, cache=caches[1])
        keep_alive.append(tracked)
        assert segki_graph_valid(tracked)

        with torch.no_grad():
            inj_attn.q_norm.weight.add_(1.5)
            inj_attn.k_norm.weight.add_(2.5)
            fresh2 = copy.deepcopy(ref_attn)
            fresh2.load_state_dict(inj_attn.state_dict())
            assert install_decode_attention(fresh2,
                                            write_pos,
                                            op,
                                            cos_table=cos_t if tables else None,
                                            sin_table=sin_t if tables else None) == 1
            if mode == "q_only":
                fresh2._ki_k_norm_w = None
            _restore_kv(caches, saved_keys, saved_values)
            y_stale, _ = inj_attn(x_static, attention_mask=None, position_embeddings=pe_dec, cache=caches[1])
            _restore_kv(caches, saved_keys, saved_values)
            y_fresh_after, _ = fresh2(x_static, attention_mask=None, position_embeddings=pe_dec, cache=caches[2])
        if mode in ("full_qk", "q_only"):
            # A stale norm cache must measurably diverge before refresh, or parity below proves little.
            assert not torch.allclose(y_stale.float(), y_fresh_after.float(), atol=1e-3, rtol=1e-3)

        segki_refresh(inj_attn)
        assert not segki_graph_valid(tracked)
        with pytest.raises(RolloutInvalidatedError):
            segki_replay(tracked, accelerator)

        # Pin the cached scale buffers because a stale buffer is the exact regression under test.
        if mode in ("full_qk", "q_only"):
            assert torch.equal(inj_attn._ki_q_norm_w, (1.0 + inj_attn.q_norm.weight.detach().float()).contiguous())
        else:
            assert inj_attn._ki_q_norm_w is None
        if mode == "full_qk":
            assert torch.equal(inj_attn._ki_k_norm_w, (1.0 + inj_attn.k_norm.weight.detach().float()).contiguous())
        else:
            assert inj_attn._ki_k_norm_w is None

        calls_before = spy.count("decode_attn")
        with torch.no_grad():
            _restore_kv(caches, saved_keys, saved_values)
            y_eager_after, _ = inj_attn(x_static, attention_mask=None, position_embeddings=pe_dec, cache=caches[1])
        assert spy.count("decode_attn") > calls_before
        torch_assert_close(y_eager_after.float(), y_fresh_after.float(), atol=1e-3, rtol=1e-3)

        with torch.no_grad():
            _restore_kv(caches, saved_keys, saved_values)
            for _ in range(3):
                inj_attn(x_static, attention_mask=None, position_embeddings=pe_dec, cache=caches[1])
            accelerator.synchronize()
            _restore_kv(caches, saved_keys, saved_values)
            with segki_capture(inj_attn, accelerator) as tracked2:
                out2, _ = inj_attn(x_static, attention_mask=None, position_embeddings=pe_dec, cache=caches[1])
            keep_alive.append(tracked2)
            assert segki_graph_valid(tracked2)
            _restore_kv(caches, saved_keys, saved_values)
            segki_replay(tracked2, accelerator)
            accelerator.synchronize()
        torch_assert_close(out2.float(), y_fresh_after.float(), atol=1e-3, rtol=1e-3)
    finally:
        keep_alive.clear()


def test_decode_attention_grad_fallback_and_native_no_grad():
    """Single-token bf16 decode with grad matches original attention; no-grad uses native kernels."""
    m5, cfg, rotary, cos_t, sin_t = _attention_setup()
    op = get_fused_glu_op()
    max_len, prompt_len, batch = 32, 8, 2

    torch.manual_seed(11)
    ref_attn = m5.Qwen3_5Attention(cfg, layer_idx=0).to(DEV, dtype=torch.bfloat16).train()
    inj_attn = copy.deepcopy(ref_attn).train()
    write_pos = torch.zeros((), dtype=torch.int64, device=DEV)
    spy = _NativeOpSpy(op)
    assert install_decode_attention(inj_attn, write_pos, spy, cos_table=cos_t, sin_table=sin_t) == 1

    x_prompt = torch.randn(batch, prompt_len, cfg.hidden_size, device=DEV, dtype=torch.bfloat16)
    pe_prompt = rotary(x_prompt, torch.arange(prompt_len, device=DEV)[None, :].expand(batch, -1))
    seed_cache = _static_cache(cfg, write_pos, batch, max_len)
    write_pos.zero_()
    with torch.no_grad():
        ref_attn(x_prompt, attention_mask=None, position_embeddings=pe_prompt, cache=seed_cache)
    saved_keys = seed_cache.layers[0].keys.clone()
    saved_values = seed_cache.layers[0].values.clone()

    x_dec = torch.randn(batch, 1, cfg.hidden_size, device=DEV, dtype=torch.bfloat16)
    pe_dec = _pos_emb(rotary, cfg, batch, prompt_len)
    mask = _mask(batch, max_len, prompt_len)
    grad_seed = torch.randn(batch, 1, cfg.hidden_size, device=DEV, dtype=torch.float32)

    def run_one(module, grad_enabled):
        cache = _static_cache(cfg, write_pos, batch, max_len)
        write_pos.fill_(prompt_len)
        with torch.no_grad():
            _restore_kv([cache], saved_keys, saved_values)
        x = x_dec.clone().requires_grad_(grad_enabled)
        with torch.set_grad_enabled(grad_enabled):
            out, _ = module(x, attention_mask=mask, position_embeddings=pe_dec, cache=cache)
            loss = (out.float() * grad_seed).sum()
            if grad_enabled:
                loss.backward()
        return out.detach(), x.grad

    ref_out, ref_x_grad = run_one(ref_attn, True)
    inj_out, inj_x_grad = run_one(inj_attn, True)
    torch_assert_close(inj_out.float(), ref_out.float(), atol=1e-3, rtol=1e-3)
    torch_assert_close(inj_x_grad.float(), ref_x_grad.float(), atol=1e-3, rtol=1e-3)
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        ref_w = getattr(ref_attn, name).weight
        inj_w = getattr(inj_attn, name).weight
        assert inj_w.grad is not None, name
        torch_assert_close(inj_w.grad.float(), ref_w.grad.float(), atol=1e-3, rtol=1e-3)
    assert spy.count("decode_attn") == 0 and spy.count("grouped_linear") == 0

    decode_out, _ = run_one(inj_attn, False)
    assert spy.count("decode_attn") > 0, "no-grad decode did not select native decode_attn"
    assert spy.count("grouped_linear") > 0, "no-grad decode did not select native grouped_linear"
    torch_assert_close(decode_out.float(), ref_out.float(), atol=2e-2, rtol=2e-2)


def test_shared_backend_refresh_and_graph_lifecycle():
    """Two models sharing one stateful native backend deduplicate refresh and retire each other's graphs."""
    op = _NativeOpSpy(get_fused_glu_op())
    accelerator = get_accelerator()
    torch.manual_seed(21)

    def make_model():
        m = torch.nn.Module()
        m.lm_head = torch.nn.Linear(128, 256, bias=False, dtype=torch.bfloat16, device=DEV)
        return m

    m1, m2 = make_model(), make_model()
    assert install_lm_head(m1, op) == 1
    assert install_lm_head(m2, op) == 1
    assert install_lm_head(m1, op) == 1
    # Repeated installs must not accumulate refresh callbacks on the shared registration list.
    assert len(m1.lm_head.__dict__["_ki_refresh_fns"]) == 1

    x = torch.randn(16, 1, 128, dtype=torch.bfloat16, device=DEV)
    keep_alive = []
    try:
        with torch.no_grad():
            y1_before = m1.lm_head(x)
            m2.lm_head(x)
        assert op.count("grouped_linear") > 0, "expected native grouped_linear on b=16"
        torch_assert_close(y1_before.float(),
                           torch.nn.functional.linear(x, m1.lm_head.weight).float(),
                           atol=2e-2,
                           rtol=2e-2)

        for _ in range(3):
            with torch.no_grad():
                m1.lm_head(x)
        accelerator.synchronize()
        with torch.no_grad(), segki_capture(m1, accelerator) as graph1:
            m1.lm_head(x)
        keep_alive.append(graph1)
        assert segki_graph_valid(graph1)

        with torch.no_grad():
            m1.lm_head.weight.add_(0.5)
        gen_before = segki_backend_generation()
        refresh_calls_before = op.count("refresh_weights")
        segki_refresh(m2)
        assert segki_backend_generation() == gen_before + 1
        assert op.count("refresh_weights") == refresh_calls_before + 1
        # m1's graph reads the shared backend cache, so refreshing m2 must retire it too.
        assert not segki_graph_valid(graph1)
        with pytest.raises(RolloutInvalidatedError):
            segki_replay(graph1, accelerator)

        with torch.no_grad():
            y1_after = m1.lm_head(x)
            y2_after = m2.lm_head(x)
        expected1 = torch.nn.functional.linear(x, m1.lm_head.weight)
        torch_assert_close(y1_after.float(), expected1.float(), atol=2e-2, rtol=2e-2)
        torch_assert_close(y2_after.float(),
                           torch.nn.functional.linear(x, m2.lm_head.weight).float(),
                           atol=2e-2,
                           rtol=2e-2)

        with torch.no_grad():
            for _ in range(3):
                m1.lm_head(x)
            accelerator.synchronize()
            with segki_capture(m1, accelerator) as graph2:
                replay_out = m1.lm_head(x)
        keep_alive.append(graph2)
        assert segki_graph_valid(graph2)
        with torch.no_grad():
            segki_replay(graph2, accelerator)
            accelerator.synchronize()
        torch_assert_close(replay_out.float(), expected1.float(), atol=2e-2, rtol=2e-2)
    finally:
        keep_alive.clear()


class TestLmHeadOnDeviceContract(DistributedTest):
    """TP=2 LM-head native grouped_linear decode and grad-enabled fallback on native hardware."""

    world_size = 2

    def test_lm_head_native_decode_and_grad_fallback(self):
        torch.manual_seed(31)
        device = get_accelerator().current_device_name()
        hidden_size, vocab_size = 128, 256
        group = dist.new_group(ranks=[0, 1])

        class RowParallel(LinearAllreduce):

            def __init__(self, mp_group):
                torch.nn.Module.__init__(self)
                self.mp_group = mp_group

        model = torch.nn.Module()
        model.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False, dtype=torch.bfloat16, device=device)
        model.o_proj = RowParallel(group)
        reference = copy.deepcopy(model.lm_head)

        spy = _NativeOpSpy(get_fused_glu_op())
        assert install_lm_head(model, spy) == 1

        for b_sz in (16, 32):
            torch.manual_seed(100 + b_sz)
            hidden = torch.randn(b_sz, 1, hidden_size, dtype=torch.bfloat16, device=device)
            before = spy.count("grouped_linear")
            with torch.no_grad():
                logits = model.lm_head(hidden)
            assert spy.count("grouped_linear") == before + 1
            assert spy.linear_rows[-1] == (b_sz, vocab_size // 2)
            expected = torch.nn.functional.linear(hidden, model.lm_head.weight)
            torch_assert_close(logits.float(), expected.float(), atol=2e-2, rtol=2e-2)

        for b_sz in (1, 8, 64):
            torch.manual_seed(200 + b_sz)
            hidden = torch.randn(b_sz, 1, hidden_size, dtype=torch.bfloat16, device=device)
            before = spy.count("grouped_linear")
            with torch.no_grad():
                logits = model.lm_head(hidden)
            assert spy.count("grouped_linear") == before
            expected = torch.nn.functional.linear(hidden, model.lm_head.weight)
            torch_assert_close(logits.float(), expected.float(), atol=1e-2, rtol=1e-2)

        # b=16 would take the grouped_linear + all_gather branch if grad-mode admission regressed.
        torch.manual_seed(300)
        base_hidden = torch.randn(16, 1, hidden_size, dtype=torch.bfloat16, device=device)
        grad_seed = torch.randn(16, 1, vocab_size, dtype=torch.float32, device=device)
        optimizer = torch.optim.SGD(model.lm_head.parameters(), lr=0.05)
        ref_optimizer = torch.optim.SGD(reference.parameters(), lr=0.05)

        native_before = spy.count("grouped_linear")
        for _ in range(2):
            optimizer.zero_grad()
            ref_optimizer.zero_grad()
            h_inj = base_hidden.clone().requires_grad_(True)
            h_ref = base_hidden.clone().requires_grad_(True)
            logits_inj = model.lm_head(h_inj)
            logits_ref = reference(h_ref)
            torch_assert_close(logits_inj.float(), logits_ref.float(), atol=1e-3, rtol=1e-3)
            (logits_inj.float() * grad_seed).sum().backward()
            (logits_ref.float() * grad_seed).sum().backward()
            assert model.lm_head.weight.grad is not None
            torch_assert_close(model.lm_head.weight.grad.float(), reference.weight.grad.float(), atol=5e-3, rtol=5e-2)
            torch_assert_close(h_inj.grad.float(), h_ref.grad.float(), atol=5e-3, rtol=5e-2)
            optimizer.step()
            ref_optimizer.step()
        assert spy.count("grouped_linear") == native_before

        segki_refresh(model)
        with torch.no_grad():
            after = model.lm_head(base_hidden)
            expected_after = reference(base_hidden)
        assert spy.count("grouped_linear") > native_before
        torch_assert_close(after.float(), expected_after.float(), atol=2e-2, rtol=2e-2)
