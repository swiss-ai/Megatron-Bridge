# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# Copyright (c) 2026, Swiss AI Initiative. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for the Apertus2 model bridge."""

import os
from types import SimpleNamespace

import pytest
import torch
from megatron.core.activations import sssglu_act
from megatron.core.ssm.kimi_delta_attention import KimiDeltaAttention
from megatron.training.models.gpt import GPTModelBuilder

from megatron.bridge.models.apertus2.apertus2_bridge import Apertus2Bridge
from megatron.bridge.models.apertus2.apertus2_builder import Apertus2ModelBuilder
from megatron.bridge.models.apertus2.apertus2_mapping import (
    build_apertus2_mapping_registry,
)
from megatron.bridge.models.apertus2.apertus2_provider import (
    Apertus2ModelProvider,
    _preserve_kda_decay_parameters,
    _validate_kda_a_log_layout,
)
from megatron.bridge.models.gpt_provider import GPTModelProvider


def _hf_config(**overrides):
    values = {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "attention_output_gate": True,
        "embedding_multiplier": 8.0,
        "gate_lower_bound": -5.0,
        "head_dim": 8,
        "hidden_act": "sssglu",
        "hidden_size": 64,
        "initializer_range": 0.02,
        "intermediate_size": 128,
        "layer_types": [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        "linear_attn_output_gate_bias": True,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 8,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 8,
        "max_position_embeddings": 8192,
        "moe_intermediate_size": 32,
        "moe_latent_size": 16,
        "moe_layer_freq": [0, 1, 1, 1],
        "moe_router_quantile_balancing_method": "sigmoid",
        "n_group": 1,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "no_rope_layers": [1, 1, 0, 1],
        "norm_topk_prob": True,
        "num_attention_heads": 8,
        "num_experts_per_tok": 2,
        "num_hidden_layers": 4,
        "num_key_value_heads": 4,
        "residual_multiplier": (2 * 4) ** -0.5,
        "rms_norm_eps": 1e-5,
        "rope_parameters": {
            "rope_type": "llama3",
            "rope_theta": 500000.0,
            "factor": 8.0,
            "partial_rotary_factor": 1.0,
        },
        "routed_scaling_factor": 2.5,
        "sandwich_norm": True,
        "sliding_window": None,
        "tie_word_embeddings": False,
        "torch_dtype": torch.bfloat16,
        "use_qk_norm": True,
        "use_quantile_balancing": True,
        "vocab_size": 256,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _provider(**overrides):
    values = {
        "activation_func": sssglu_act,
        "add_bias_linear": False,
        "add_qkv_bias": False,
        "attention_dropout": 0.0,
        "attention_output_gate": True,
        "bf16": True,
        "ffn_hidden_size": 128,
        "hidden_dropout": 0.0,
        "hidden_size": 64,
        "init_method_std": 0.02,
        "kv_channels": 8,
        "layer_types": (
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ),
        "layernorm_epsilon": 1e-5,
        "linear_attention_freq": [1, 1, 1, 0],
        "linear_attention_safe_output_gate": True,
        "linear_attention_safe_output_gate_lower_bound": -5.0,
        "kda_legacy_gate_out_proj_bias": True,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 8,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 8,
        "moe_ffn_hidden_size": 32,
        "moe_latent_size": 16,
        "moe_layer_freq": [0, 1, 1, 1],
        "moe_router_group_topk": None,
        "moe_router_load_balancing_type": "quantile_balancing",
        "moe_router_num_groups": None,
        "moe_router_quantile_balancing_method": "histogram",
        "moe_router_score_function": "sigmoid",
        "moe_router_topk": 2,
        "moe_router_topk_scaling_factor": 2.5,
        "moe_shared_expert_intermediate_size": 32,
        "no_rope_freq": [0, 0, 1, 0],
        "normalization": "RMSNorm",
        "num_attention_heads": 8,
        "num_layers": 4,
        "num_moe_experts": 8,
        "num_query_groups": 4,
        "residual_output_scaling": True,
        "rope_scaling": True,
        "rope_scaling_factor": 8.0,
        "rotary_base": 500000.0,
        "rotary_percent": 1.0,
        "sandwich_norm": True,
        "scale_embeddings_by_sqrt_hidden": True,
        "seq_length": 8192,
        "share_embeddings_and_output_weights": False,
        "vocab_size": 256,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.unit
class TestApertus2ConfigConversion:
    def test_hf_to_megatron_preserves_apertus2_semantics(self):
        result = Apertus2Bridge().hf_config_to_provider_kwargs(_hf_config())

        assert result["layer_types"] == tuple(_hf_config().layer_types)
        assert result["linear_attention_freq"] == [1, 1, 1, 0]
        assert result["no_rope_freq"] == [0, 0, 1, 0]
        assert result["moe_layer_freq"] == [0, 1, 1, 1]
        assert result["moe_router_load_balancing_type"] == "quantile_balancing"
        assert result["moe_router_quantile_balancing_method"] == "histogram"
        assert result["moe_router_enable_expert_bias"] is False
        assert result["bf16"] is True
        assert result["fp16"] is False
        assert result["params_dtype"] is torch.bfloat16
        assert result["activation_func"] is sssglu_act
        assert result["linear_attn_a_log_per_channel"] is False
        assert result["kda_legacy_gate_out_proj_bias"] is True
        assert (
            Apertus2Bridge().hf_config_to_provider_kwargs(_hf_config(linear_attn_output_gate_bias=False))[
                "kda_legacy_gate_out_proj_bias"
            ]
            is False
        )
        unspecified_config = _hf_config()
        del unspecified_config.linear_attn_output_gate_bias
        assert (
            Apertus2Bridge().hf_config_to_provider_kwargs(unspecified_config)["kda_legacy_gate_out_proj_bias"] is False
        )
        assert (
            Apertus2Bridge().hf_config_to_provider_kwargs(_hf_config(linear_attn_output_gate_bias=None))[
                "kda_legacy_gate_out_proj_bias"
            ]
            is False
        )
        assert Apertus2ModelProvider().kda_legacy_gate_out_proj_bias is False
        assert (
            Apertus2Bridge().hf_config_to_provider_kwargs(_hf_config(linear_attn_output_gate_bias=True))[
                "kda_legacy_gate_out_proj_bias"
            ]
            is True
        )

    def test_per_channel_a_log_layout_round_trips(self):
        bridge = Apertus2Bridge()
        config = _hf_config(linear_attn_a_log_per_channel=True)

        assert bridge.hf_config_to_provider_kwargs(config)["linear_attn_a_log_per_channel"] is True
        assert bridge.hf_config_to_model_config(config).transformer.linear_attn_a_log_per_channel is True
        assert (
            bridge.megatron_to_hf_config(_provider(linear_attn_a_log_per_channel=True))[
                "linear_attn_a_log_per_channel"
            ]
            is True
        )
        assert bridge.megatron_to_hf_config(_provider())["linear_attn_a_log_per_channel"] is False

    def test_rejects_non_boolean_a_log_layout(self):
        with pytest.raises(ValueError, match="linear_attn_a_log_per_channel must be a boolean"):
            Apertus2Bridge().hf_config_to_provider_kwargs(_hf_config(linear_attn_a_log_per_channel="true"))

    @pytest.mark.parametrize(
        ("hf_method", "native_method"),
        [
            ("sigmoid", "histogram"),
            ("average", "average"),
            ("histogram", "histogram"),
            ("legacy", "legacy_average"),
            ("legacy_average", "legacy_average"),
            ("marin_histogram", "marin_histogram"),
            ("marin_exact", "marin_exact"),
        ],
    )
    def test_hf_to_megatron_preserves_qb_method(self, hf_method, native_method):
        result = Apertus2Bridge().hf_config_to_provider_kwargs(
            _hf_config(moe_router_quantile_balancing_method=hf_method)
        )

        assert result["moe_router_quantile_balancing_method"] == native_method

    @pytest.mark.parametrize(
        ("native_method", "hf_method"),
        [
            ("average", "sigmoid"),
            ("histogram", "sigmoid"),
            ("legacy_average", "legacy"),
            ("marin_histogram", "legacy"),
            ("marin_exact", "legacy"),
        ],
    )
    def test_native_qb_method_exports_matching_score_space(self, native_method, hf_method):
        result = Apertus2Bridge.megatron_to_hf_config(_provider(moe_router_quantile_balancing_method=native_method))

        assert result["moe_router_quantile_balancing_method"] == hf_method

    def test_unsupported_qb_method_is_rejected(self):
        with pytest.raises(ValueError, match="Unsupported quantile balancing method"):
            Apertus2Bridge().hf_config_to_provider_kwargs(_hf_config(moe_router_quantile_balancing_method="unknown"))
        with pytest.raises(ValueError, match="Unsupported quantile balancing method"):
            Apertus2Bridge.megatron_to_hf_config(_provider(moe_router_quantile_balancing_method="unknown"))

    def test_builder_config_preserves_apertus2_fields(self):
        result = Apertus2Bridge().hf_config_to_model_config(_hf_config())

        assert result.num_layers == 4
        assert result.num_moe_experts == 8
        assert result.moe_layer_freq == [0, 1, 1, 1]
        assert result.experimental_attention_variant == "kda"
        assert result.linear_attention_freq == [1, 1, 1, 0]
        assert result.moe_router_load_balancing_type == "quantile_balancing"
        assert result.moe_router_quantile_balancing_method == "histogram"
        assert result.moe_shared_expert_intermediate_size == 32
        assert result.bf16 is True
        assert result.fp16 is False
        assert result.params_dtype is torch.bfloat16
        assert result.share_embeddings_and_output_weights is False
        assert result.transformer.layer_types == tuple(_hf_config().layer_types)
        assert result.transformer.kda_legacy_gate_out_proj_bias is True
        assert result.transformer.linear_attn_a_log_per_channel is False
        assert result.transformer_layer_spec is None

    def test_non_qb_routing_is_rejected(self):
        with pytest.raises(ValueError, match="only quantile balancing"):
            Apertus2Bridge().hf_config_to_provider_kwargs(_hf_config(use_quantile_balancing=False))

    def test_native_non_qb_checkpoint_is_rejected(self):
        provider = _provider()
        provider.moe_router_load_balancing_type = "aux_loss"
        with pytest.raises(ValueError, match="only quantile balancing"):
            Apertus2Bridge.megatron_to_hf_config(provider)

    def test_qb_with_native_expert_bias_is_rejected(self):
        with pytest.raises(ValueError, match="expert_bias=False"):
            Apertus2Bridge().hf_config_to_provider_kwargs(_hf_config(moe_router_enable_expert_bias=True))

    @pytest.mark.parametrize(
        ("use_qb", "routing"),
        [
            (False, "quantile_balancing"),
            (True, "aux_loss"),
            (False, ["quantile_balancing", "seq_aux_loss"]),
        ],
    )
    def test_rejects_contradictory_quantile_balancing_config(self, use_qb, routing):
        config = _hf_config(
            use_quantile_balancing=use_qb,
            moe_router_load_balancing_type=routing,
        )

        with pytest.raises(ValueError, match="use_quantile_balancing must"):
            Apertus2Bridge().hf_config_to_provider_kwargs(config)

    def test_megatron_to_hf_config_is_reloadable(self):
        result = Apertus2Bridge.megatron_to_hf_config(_provider())

        assert result["architectures"] == ["Apertus2KDAForCausalLM"]
        assert result["model_type"] == "apertus2"
        assert result["hidden_act"] == "sssglu"
        assert result["torch_dtype"] == "bfloat16"
        assert result["layer_types"] == list(_provider().layer_types)
        assert result["no_rope_layers"] == [1, 1, 0, 1]
        assert result["moe_layer_freq"] == [0, 1, 1, 1]
        assert result["first_k_dense_replace"] == 1
        assert result["n_routed_experts"] == 8
        assert result["n_shared_experts"] == 1
        assert result["use_quantile_balancing"] is True
        assert result["moe_router_quantile_balancing_method"] == "sigmoid"
        assert result["rope_parameters"] == {
            "rope_type": "llama3",
            "rope_theta": 500000.0,
            "partial_rotary_factor": 1.0,
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
        }
        assert result["linear_num_key_heads"] == 4
        assert result["linear_num_value_heads"] == 4
        assert result["gate_lower_bound"] == -5.0
        assert result["linear_attn_output_gate_bias"] is True
        assert "num_experts" not in result
        assert "num_local_experts" not in result
        assert "rope_theta" not in result

    def test_export_keeps_kda_decay_parameters_in_fp32(self):
        weights = {
            "model.layers.0.self_attn.q_proj.weight": torch.ones(2, dtype=torch.float32),
            "model.layers.0.self_attn.A_log": torch.ones(2, dtype=torch.bfloat16),
            "model.layers.0.self_attn.dt_bias": torch.ones(2, dtype=torch.bfloat16),
            "integer_buffer": torch.ones(2, dtype=torch.int64),
        }

        result = Apertus2Bridge._cast_export_weight_dtype(weights, torch.bfloat16)

        assert result["model.layers.0.self_attn.q_proj.weight"].dtype is torch.bfloat16
        assert result["model.layers.0.self_attn.A_log"].dtype is torch.float32
        assert result["model.layers.0.self_attn.dt_bias"].dtype is torch.float32
        assert result["integer_buffer"].dtype is torch.int64

    def test_softmax_export_uses_standard_architecture_and_omits_kda_geometry(self):
        result = Apertus2Bridge.megatron_to_hf_config(
            _provider(
                layer_types=("full_attention",) * 4,
                linear_attention_freq=[0, 0, 0, 0],
                linear_attention_safe_output_gate=False,
            )
        )

        assert result["architectures"] == ["Apertus2ForCausalLM"]
        assert "linear_num_key_heads" not in result
        assert "gate_lower_bound" not in result


@pytest.mark.unit
class TestApertus2MixedPrecision:
    @pytest.mark.parametrize("per_channel", [False, True])
    def test_provider_uses_requested_a_log_layout_during_build(self, monkeypatch, per_channel):
        monkeypatch.setenv("KDA_ALOG_PER_CHANNEL", "previous")
        seen = []

        def fake_provide(*args, **kwargs):
            seen.append(os.environ["KDA_ALOG_PER_CHANNEL"])
            return torch.nn.Module()

        monkeypatch.setattr(GPTModelProvider, "provide", fake_provide)
        Apertus2ModelProvider(linear_attn_a_log_per_channel=per_channel).provide()

        assert seen == ["1" if per_channel else "0"]
        assert os.environ["KDA_ALOG_PER_CHANNEL"] == "previous"

    @pytest.mark.parametrize("per_channel", [False, True])
    def test_builder_uses_requested_a_log_layout_during_build(self, monkeypatch, per_channel):
        monkeypatch.setenv("KDA_ALOG_PER_CHANNEL", "previous")
        seen = []

        def fake_build_model(*args, **kwargs):
            seen.append(os.environ["KDA_ALOG_PER_CHANNEL"])
            return torch.nn.Module()

        monkeypatch.setattr(GPTModelBuilder, "build_model", fake_build_model)
        config = Apertus2Bridge().hf_config_to_model_config(_hf_config(linear_attn_a_log_per_channel=per_channel))
        Apertus2ModelBuilder(config).build_model(pg_collection=None)

        assert seen == ["1" if per_channel else "0"]
        assert os.environ["KDA_ALOG_PER_CHANNEL"] == "previous"

    @pytest.mark.parametrize("per_channel", [False, True])
    def test_rejects_kda_a_log_shape_mismatch(self, per_channel):
        model = torch.nn.Module()
        module = KimiDeltaAttention.__new__(KimiDeltaAttention)
        torch.nn.Module.__init__(module)
        module.num_v_heads_local_tp = 2
        module.key_head_dim = 4
        module.A_log = torch.nn.Parameter(torch.ones(2 if per_channel else 8))
        model.add_module("kda", module)

        with pytest.raises(ValueError, match="KDA A_log has shape"):
            _validate_kda_a_log_layout(model, per_channel)

        module.A_log = torch.nn.Parameter(torch.ones(8 if per_channel else 2))
        _validate_kda_a_log_layout(model, per_channel)

    def test_provider_registers_kda_precision_hook(self):
        provider = Apertus2ModelProvider()

        assert _preserve_kda_decay_parameters in provider._pre_wrap_hooks
        assert provider.kda_legacy_gate_out_proj_bias is False

    def test_preserves_kda_decay_parameters_in_fp32(self):
        module = KimiDeltaAttention.__new__(KimiDeltaAttention)
        torch.nn.Module.__init__(module)
        module.A_log = torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
        module.dt_bias = torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16))

        result = _preserve_kda_decay_parameters([module])

        assert result == [module]
        assert module.A_log.dtype is torch.float32
        assert module.dt_bias.dtype is torch.float32
        assert module._keep_in_float32_parameter_names == ("A_log", "dt_bias")


@pytest.mark.unit
class TestApertus2MappingRegistry:
    def test_non_qb_registry_is_rejected(self):
        with pytest.raises(ValueError, match="only quantile balancing"):
            build_apertus2_mapping_registry(_hf_config(use_quantile_balancing=False))

    def test_qb_registry_maps_beta_instead_of_correction_bias(self):
        registry = build_apertus2_mapping_registry(_hf_config())
        megatron_params = {str(mapping.megatron_param) for mapping in registry.mappings}

        assert "decoder.layers.1.mlp.router.qb_beta" in megatron_params
        assert "decoder.layers.1.mlp.router.expert_bias" not in megatron_params
        mapping = registry.megatron_to_hf_lookup("decoder.layers.1.mlp.router.qb_beta")
        assert mapping.hf_param == "model.layers.1.mlp.gate.qb_beta"


@pytest.mark.unit
class TestApertus2ArchitectureVersions:
    def test_export_assigns_versions_0_1_through_0_4(self):
        v01 = Apertus2Bridge.megatron_to_hf_config(
            _provider(kda_legacy_gate_out_proj_bias=True, linear_attn_a_log_per_channel=False)
        )
        assert v01["apertus2_architecture_version"] == "0.1"
        assert v01["embedding_norm"] is False
        assert v01["residual_gate"] is False
        assert v01["residual_gate_temperature"] is None
        assert v01["residual_gate_eps"] is None
        assert v01["residual_multiplier"] == pytest.approx((2 * 4) ** -0.5)

        v02 = Apertus2Bridge.megatron_to_hf_config(
            _provider(
                kda_legacy_gate_out_proj_bias=False,
                linear_attn_a_log_per_channel=True,
                moe_router_quantile_balancing_method="marin_exact",
            )
        )
        assert v02["apertus2_architecture_version"] == "0.2"
        assert v02["moe_router_quantile_balancing_method"] == "legacy"
        assert v02["embedding_norm"] is False
        assert v02["residual_gate"] is False

        v03 = Apertus2Bridge.megatron_to_hf_config(
            _provider(
                kda_legacy_gate_out_proj_bias=False,
                linear_attn_a_log_per_channel=True,
                embedding_norm=True,
            )
        )
        assert v03["apertus2_architecture_version"] == "0.3"
        assert v03["embedding_norm"] is True
        assert v03["residual_gate"] is False
        assert v03["residual_multiplier"] == pytest.approx((2 * 4) ** -0.5)

        v04 = Apertus2Bridge.megatron_to_hf_config(
            _provider(
                kda_legacy_gate_out_proj_bias=False,
                linear_attn_a_log_per_channel=True,
                embedding_norm=True,
                residual_gate=True,
                residual_gate_temperature=0.3,
                residual_output_scaling=True,
            )
        )
        assert v04["apertus2_architecture_version"] == "0.4"
        assert v04["embedding_norm"] is True
        assert v04["residual_gate"] is True
        assert v04["residual_gate_temperature"] == pytest.approx(0.3)
        assert v04["residual_gate_eps"] == pytest.approx(1e-3)
        # residual_gate replaces residual_output_scaling in forward.
        assert v04["residual_multiplier"] == 1.0

    def test_v03_and_v04_round_trip_through_provider_and_builder(self):
        bridge = Apertus2Bridge()
        v03_cfg = _hf_config(
            apertus2_architecture_version="0.3",
            linear_attn_output_gate_bias=False,
            linear_attn_a_log_per_channel=True,
            embedding_norm=True,
            residual_gate=False,
        )
        v03_kwargs = bridge.hf_config_to_provider_kwargs(v03_cfg)
        assert v03_kwargs["embedding_norm"] is True
        assert v03_kwargs["residual_gate"] is False
        assert bridge.hf_config_to_model_config(v03_cfg).transformer.embedding_norm is True

        v04_cfg = _hf_config(
            apertus2_architecture_version="0.4",
            linear_attn_output_gate_bias=False,
            linear_attn_a_log_per_channel=True,
            embedding_norm=True,
            residual_gate=True,
            residual_gate_temperature=0.3,
            residual_gate_eps=1e-3,
            residual_multiplier=1.0,
        )
        v04_kwargs = bridge.hf_config_to_provider_kwargs(v04_cfg)
        assert v04_kwargs["embedding_norm"] is True
        assert v04_kwargs["residual_gate"] is True
        assert v04_kwargs["residual_gate_temperature"] == pytest.approx(0.3)
        assert v04_kwargs["residual_output_scaling"] is False
        v04_model_cfg = bridge.hf_config_to_model_config(v04_cfg)
        assert v04_model_cfg.transformer.embedding_norm is True
        assert v04_model_cfg.transformer.residual_gate is True
        assert v04_model_cfg.transformer.residual_gate_temperature == pytest.approx(0.3)

    def test_legacy_int_versions_remain_readable(self):
        bridge = Apertus2Bridge()
        legacy_v1 = bridge.hf_config_to_provider_kwargs(_hf_config(apertus2_architecture_version=1))
        assert legacy_v1["embedding_norm"] is False
        assert legacy_v1["residual_gate"] is False

        legacy_v2 = bridge.hf_config_to_provider_kwargs(
            _hf_config(
                apertus2_architecture_version=2,
                embedding_folding={"source_embedding_norm": True, "folded": "column_gains"},
            )
        )
        assert legacy_v2["embedding_norm"] is False
        assert legacy_v2["residual_gate"] is False

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            ({"apertus2_architecture_version": "0.5"}, "must be one of"),
            ({"apertus2_architecture_version": True}, "must be one of"),
            ({"apertus2_architecture_version": "0.1", "embedding_norm": True}, "does not support"),
            (
                {"apertus2_architecture_version": "0.1", "linear_attn_a_log_per_channel": True},
                "linear_attn_a_log_per_channel",
            ),
            ({"apertus2_architecture_version": "0.2", "embedding_norm": True}, "does not support"),
            ({"apertus2_architecture_version": "0.3", "embedding_norm": False}, "requires embedding_norm=True"),
            (
                {"apertus2_architecture_version": "0.3", "embedding_norm": True, "residual_gate": True},
                "residual_gate=False",
            ),
            ({"apertus2_architecture_version": "0.4", "residual_gate": False}, "requires residual_gate=True"),
            ({"residual_gate": True, "sandwich_norm": False}, "requires sandwich_norm=True"),
            ({"residual_gate": True, "residual_gate_temperature": 0.0}, "positive number"),
            ({"residual_gate": True, "residual_gate_eps": 1e-5}, "fixed eps=0.001"),
            ({"residual_gate": False, "residual_gate_temperature": 0.3}, "only valid when residual_gate=True"),
            ({"residual_gate": False, "residual_gate_eps": 1e-3}, "only valid when residual_gate=True"),
            (
                {"apertus2_architecture_version": "0.3", "embedding_norm": True, "embedding_folding": {"a": 1}},
                "embedding_folding is not used",
            ),
            ({"apertus2_architecture_version": 2}, "source_embedding_norm=true"),
        ],
    )
    def test_rejects_inconsistent_architecture_versions_and_flags(self, overrides, message):
        with pytest.raises(ValueError, match=message):
            Apertus2Bridge().hf_config_to_provider_kwargs(_hf_config(**overrides))

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            ({"share_embeddings_and_output_weights": True}, "untied"),
            ({"layernorm_zero_centered_gamma": True}, "zero_centered_gamma"),
            ({"use_mup": True, "mup_embedding_mult": 2.0}, "MuP embedding multiplier"),
            ({"embedding_norm": True, "normalization": "LayerNorm"}, "requires RMSNorm"),
            ({"embedding_norm": True, "mtp_num_layers": 1}, "multi-token prediction"),
            ({"residual_gate": True, "sandwich_norm": False}, "requires sandwich_norm=True"),
            ({"residual_gate": True, "residual_gate_temperature": 0.0}, "positive number"),
            ({"residual_gate": True, "mtp_num_layers": 1}, "multi-token prediction"),
        ],
    )
    def test_export_rejects_unsupported_version_features(self, overrides, message):
        with pytest.raises(ValueError, match=message):
            Apertus2Bridge.megatron_to_hf_config(_provider(**overrides))

    def test_mcore_support_guard_fails_fast_when_fields_absent(self, monkeypatch):
        from megatron.bridge.models.apertus2 import apertus2_provider

        monkeypatch.setattr(apertus2_provider, "fields", lambda _cls: [])
        with pytest.raises(ValueError, match="TransformerConfig.embedding_norm"):
            apertus2_provider._validate_mcore_arch_support(SimpleNamespace(embedding_norm=True, residual_gate=False))
        with pytest.raises(ValueError, match="TransformerConfig.residual_gate"):
            apertus2_provider._validate_mcore_arch_support(SimpleNamespace(embedding_norm=False, residual_gate=True))
