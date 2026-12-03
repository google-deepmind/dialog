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
import pytest

_TOOL = {
    'name': 'get_weather',
    'description': 'Get the weather.',
    'inputSchema': {
        'type': 'object',
        'properties': {'unit': {'type': 'string'}, 'city': {'type': 'string'}},
        'required': ['city'],
    },
    '_meta': {'internal': True},
}


def test_tool():
  assert dialog.Tool(_TOOL).as_text() == (
      '<|tool>declaration:get_weather{description:<|"|>Get the'
      ' weather.<|"|>,parameters:{properties:{city:{type:<|"|>STRING<|"|>},'
      'unit:{type:<|"|>STRING<|"|>}},required:[<|"|>city<|"|>],'
      'type:<|"|>OBJECT<|"|>}}<tool|>'
  )


def test_tool_without_input_schema():
  tool = dialog.Tool({'name': 'now', 'description': 'Time.'})
  assert (
      tool.as_text()
      == '<|tool>declaration:now{description:<|"|>Time.<|"|>}<tool|>'
  )


def test_tool_call():
  call = dialog.ToolCall(
      {'name': 'get_weather', 'arguments': {'city': 'Paris'}}
  )
  assert (
      call.as_text()
      == '<|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|>'
  )


def test_tool_response():
  response = dialog.ToolResponse(
      {'name': 'get_weather', 'structuredContent': {'temp': 21}}
  )
  assert response.data.name == 'get_weather'
  assert response.data.response == {'temp': 21}
  assert response.data.is_error is False
  assert response.as_text() == (
      '<|tool_response>response:get_weather{temp:21}<tool_response|>'
  )


def test_tool_response_requires_name():
  with pytest.raises(ValueError, match='requires a `name` field'):
    dialog.ToolResponse({'structuredContent': {'temp': 21}})


def test_tool_round_trip_from_text():
  conv = dialog.Conversation(
      dialog.System(dialog.Tool(_TOOL)),
      dialog.Model(
          dialog.ToolCall(
              {'name': 'get_weather', 'arguments': {'city': 'Paris'}}
          ),
          dialog.ToolResponse(
              {'name': 'get_weather', 'structuredContent': {'temp': 21}}
          ),
      ),
  )
  text = conv.as_text()
  assert dialog.Conversation(text).as_text() == text
