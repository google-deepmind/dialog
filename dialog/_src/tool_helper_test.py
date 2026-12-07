# Copyright 2026 The dialog Authors.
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

# Most tests are internal in `_src/gemini_example/` to ensure consistency
# between dialog and gemini_example standard formatter.
# TODO(epot): Move tests here while stipping gemini_example.

import dialog
from dialog._src import tool_helper
from dialog._src.string import tool_grammar
import pytest


def test_tool():
  pass


@pytest.mark.parametrize(
    'value',
    [
        1e-05,
        -2.5e-08,
        1.5e300,
        0.1,
        -3,
        0,
        12345678901234567890,
        1.25,
    ],
)
def test_number_round_trip(value: float):
  text = 'response:f' + tool_helper._json_to_text({'x': value, 'l': [value]})
  data = tool_grammar.parse(text).as_conversation(kind='tool_response')
  assert data == {
      'name': 'f',
      'structuredContent': {'x': value, 'l': [value]},
  }


@pytest.mark.parametrize(
    'text, expected',
    [
        ('1e-5', 1e-5),
        ('1E5', 1e5),
        ('-1.5e+3', -1.5e3),
        ('2.5E-2', 2.5e-2),
    ],
)
def test_parse_exponent_numbers(text: str, expected: float):
  # Model outputs may use any JSON number syntax.
  data = tool_grammar.parse(f'call:f{{x:{text}}}').as_conversation(
      kind='tool_call'
  )
  assert data['arguments'] == {'x': expected}
  assert isinstance(data['arguments']['x'], float)


def test_conversation_round_trip_small_float():
  conv = dialog.Conversation(
      dialog.User('How likely?'),
      dialog.Model(
          dialog.ToolCall({'name': 'classify', 'arguments': {'text': 'hi'}}),
          dialog.ToolResponse({
              'name': 'classify',
              'structuredContent': {'label': 'spam', 'p': 3.2e-06},
          }),
          'Very unlikely.',
      ),
  )
  text = conv.as_text(training=True)
  conv2 = dialog.Conversation(text)
  assert conv2.as_text(training=True) == text
  response = conv2[-1].chunks[1]
  assert response.data.response == {'label': 'spam', 'p': 3.2e-06}
