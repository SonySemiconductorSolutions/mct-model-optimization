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
from torch.nn import Conv2d, Linear

from model_compression_toolkit.core.common import BaseNode
from model_compression_toolkit.core.common.graph.functional_node import FunctionalNode
from model_compression_toolkit.core.pytorch.graph_substitutions.substitutions.residual_collapsing import \
    residual_collapsing_node_matchers

IN_CHANNELS = 4


def _create_conv_node(groups: int) -> BaseNode:
    """Creates a Conv2d node whose framework attributes hold the given groups."""
    return BaseNode(name=f"conv_groups_{groups}",
                    framework_attr={'groups': groups},
                    input_shape=(1, IN_CHANNELS, 8, 8),
                    output_shape=(1, IN_CHANNELS, 8, 8),
                    weights={},
                    layer_class=Conv2d)


def _create_add_node() -> FunctionalNode:
    """Creates an add node."""
    return FunctionalNode(name="add",
                          framework_attr={},
                          input_shape=((1, IN_CHANNELS, 8, 8), (1, IN_CHANNELS, 8, 8)),
                          output_shape=(1, IN_CHANNELS, 8, 8),
                          weights={},
                          layer_class=torch.add,
                          op_call_args=[],
                          op_call_kwargs={},
                          functional_op=torch.add)


class TestResidualCollapsingMatcher:
    """Tests that the residual collapsing matchers select only non-grouped convolutions."""

    @pytest.mark.parametrize("groups, expected", [
        (1, True),
        (2, False),
        (IN_CHANNELS, False),  # depthwise convolution
    ])
    def test_first_node_matches_only_non_grouped_conv(self, groups: int, expected: bool):
        first_node, _ = residual_collapsing_node_matchers()

        assert bool(first_node.apply(_create_conv_node(groups))) is expected

    def test_first_node_does_not_match_non_conv_node(self):
        first_node, _ = residual_collapsing_node_matchers()
        linear_node = BaseNode(name="linear",
                               framework_attr={'groups': 1},
                               input_shape=(1, IN_CHANNELS),
                               output_shape=(1, IN_CHANNELS),
                               weights={},
                               layer_class=Linear)

        assert not first_node.apply(linear_node)

    def test_second_node_matches_add_node(self):
        _, second_node = residual_collapsing_node_matchers()

        assert second_node.apply(_create_add_node())
