# Copyright 2026 Sony Semiconductor Solutions, Inc. All rights reserved.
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
# ==============================================================================
import pytest
import torch
from torch import nn

import model_compression_toolkit as mct

IN_CHANNELS = 4


class ResidualConvModel(nn.Module):
    """Model with a residual connection, x + conv(x), around a convolution."""

    def __init__(self, groups: int):
        super().__init__()
        self.conv = nn.Conv2d(IN_CHANNELS, IN_CHANNELS, 3, padding=1, groups=groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv(x)


def representative_data_gen():
    yield [torch.randn(1, IN_CHANNELS, 8, 8)]


class TestQuantizationForGroupedConvResidual:
    """Tests that PTQ completes for residual connections around grouped convolutions."""

    @pytest.mark.parametrize("groups", [2, IN_CHANNELS], ids=["grouped", "depthwise"])
    def test_ptq_with_residual_collapsing(self, groups: int):
        float_model = ResidualConvModel(groups).eval()
        tpc = mct.get_target_platform_capabilities("6.0")
        core_config = mct.core.CoreConfig(quantization_config=mct.core.QuantizationConfig(residual_collapsing=True))

        quantized_model, _ = mct.ptq.pytorch_post_training_quantization(float_model,
                                                                        representative_data_gen=representative_data_gen,
                                                                        target_platform_capabilities=tpc,
                                                                        core_config=core_config)

        x = next(representative_data_gen())[0]
        device = next(quantized_model.parameters()).device
        assert quantized_model(x.to(device)).shape == float_model(x).shape
