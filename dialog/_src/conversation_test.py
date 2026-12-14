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

import dialog

# Most tests are internal in `_src/gemini_example/` to ensure consistency
# between dialog and gemini_example standard formatter.


def test_add():
  conv = dialog.Conversation()

  assert len(conv) == 0  # pylint: disable=g-explicit-length-test

  conv += dialog.User('Hello')  # pyrefly: ignore[unsupported-operation]
  conv += dialog.Model('Hi')  # pyrefly: ignore[unsupported-operation]

  assert len(conv) == 2

  assert conv == dialog.Conversation(
      dialog.User('Hello'),
      dialog.Model('Hi'),
  )

  # pyrefly: ignore[unsupported-operation]
  conv = dialog.System('Be nice') + conv
  assert conv == dialog.Conversation(
      dialog.System('Be nice'),
      dialog.User('Hello'),
      dialog.Model('Hi'),
  )


_STR = """<|turn>system
You are a helpful assistant.<|tool>declaration:file_explorer{parameters:{properties:{method:{type:<|"|>STRING<|"|>},path:{type:<|"|>STRING<|"|>}},type:<|"|>OBJECT<|"|>}}<tool|><|tool>declaration:get_current_time{description:<|"|>Get the current time<|"|>}<tool|><turn|>
<|turn>user
Describe this image: <|image|><turn|>
<|turn>model
<|channel>thought
Let me think...<channel|>What a pretty turtle!"""


def test_parse():
  conv = dialog.Conversation(_STR)
  assert conv.as_text() == _STR
  assert len(conv) == 3

  conv = dialog.Conversation(
      dialog.System(
          'You are a helpful assistant.',
          dialog.Tool({
              'name': 'file_explorer',
              'inputSchema': {
                  'type': 'object',
                  'properties': {
                      'method': {'type': 'string'},
                      'path': {'type': 'string'},
                  },
              },
          }),
          dialog.Tool({
              'name': 'get_current_time',
              'description': 'Get the current time',
          }),
      ),
      dialog.User('Describe this image: ', dialog.Image(None)),  # pyrefly: ignore[bad-argument-type]
      dialog.Model(
          dialog.Thought('Let me think...'),
          'What a pretty turtle!',
      ),
  )
  assert conv.as_text() == _STR


def test_control_token_as_html_escapes_name():
  token = dialog.ControlToken(name='<img src=x onerror="alert(1)">')
  rendered = token.as_html()

  assert '<img' not in rendered
  assert (
      '<span class="control-token">'
      '&lt;img src=x onerror=&quot;alert(1)&quot;&gt;'
      '</span>'
  ) == rendered


def test_conversation_str_tool_call_as_html_escapes_payload():
  payload = '<img src=x onerror=alert(1)>'
  text = (
      '<|turn>model\n'
      f'<|tool_call>call:search{{q:<|"|>{payload}<|"|>}}<tool_call|><turn|>'
  )

  conv_str_html = dialog.ConversationStr(text).as_html()
  assert '<img' not in conv_str_html
  assert '&lt;img src=x onerror=alert(1)&gt;' in conv_str_html

  conv_html = dialog.Conversation(text).as_html()
  assert '<img' not in conv_html
  assert '&lt;img src=x onerror=alert(1)&gt;' in conv_html


def test_conversation_str_invalid_tool_call_escapes_reason_attribute():
  text = (
      '<|turn>model\n'
      '<|tool_call>call:search{"<img src=x onerror=alert(1)>}<tool_call|>'
      '<turn|>'
  )
  rendered = dialog.ConversationStr(text).as_html()

  assert '<img' not in rendered
  assert 'onerror=alert(1)>' not in rendered
  assert '&lt;img' in rendered


def test_conversation_tool_response_mcp_as_html_escapes_payload():
  conv = dialog.Conversation(
      dialog.Model(
          dialog.ToolResponse({
              'name': 'fetch_<script>',
              'structuredContent': {
                  'html': '<img src=x onerror="alert(1)">',
              },
          }),
      ),
  )
  rendered = conv.as_html()

  assert '<script>' not in rendered
  assert '<img' not in rendered
  assert '&lt;script&gt;' in rendered
  assert '&lt;img src=x onerror=&quot;alert(1)&quot;&gt;' in rendered


def test_conversation_str_ending_with_tool_call():
  conv = dialog.Conversation(
      dialog.User('What time is it?'),
      dialog.Model(
          dialog.ToolCall({'name': 'get_time', 'arguments': {'tz': 'UTC'}})
      ),
  )
  text = conv.as_text()
  assert text.endswith('<tool_call|><|tool_response>')

  # The prompt returned by `as_text()` can be parsed and displayed directly.
  assert text.as_conversation().as_text() == text
  assert 'class="invalid"' not in text.as_html()
  assert dialog.Conversation(text).as_text() == text
