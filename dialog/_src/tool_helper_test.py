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
from dialog._src import html_helper
import mcp


def test_tool():
  pass


def test_json_to_html_escapes_strings_keys_and_lists():
  payload = '<img src=x onerror="alert(1)">'
  data = {
      '<script>k</script>': payload,
      'items': ['<svg onload=alert(1)>', {'nested"key': "a'b&c"}],
  }
  rendered = html_helper.json_to_html(
      data  # pyrefly: ignore[bad-argument-type]
  )

  assert '<img' not in rendered
  assert '<script>' not in rendered
  assert '<svg' not in rendered
  assert '&lt;script&gt;k&lt;/script&gt;' in rendered
  assert (
      '"<span class="json-string">'
      '&lt;img src=x onerror=&quot;alert(1)&quot;&gt;'
      '</span>"'
  ) in rendered
  assert (
      '<span class="json-string">"&lt;svg onload=alert(1)&gt;"</span>'
      in rendered
  )
  assert 'nested&quot;key' in rendered
  assert 'a&#x27;b&amp;c' in rendered

  non_str_keys = html_helper._json_to_html(  # pylint: disable=protected-access
      {1: 'plain', False: '<img src=x>'}  # pyrefly: ignore[bad-argument-type]
  )
  assert '<img' not in non_str_keys
  assert '<span class="json-key">1</span>' in non_str_keys
  assert '<span class="json-key">False</span>' in non_str_keys
  assert '<span class="json-string">"&lt;img src=x&gt;"</span>' in non_str_keys


def test_json_to_html_preserves_quote_wrapping():
  without_quote = html_helper.json_to_html(
      {'a': 'hello'}  # pyrefly: ignore[bad-argument-type]
  )
  with_quote = html_helper.json_to_html(
      {'a': 'say "hi"'}  # pyrefly: ignore[bad-argument-type]
  )

  assert '<span class="json-string">"hello"</span>' in without_quote
  assert (
      '"<span class="json-string">say &quot;hi&quot;</span>"' in with_quote
  )


def test_summary_escapes_title_and_subtitle():
  rendered = html_helper.summary(
      title='<script>t</script>',
      subtitle='<img src=x onerror="alert(1)"> & more',
  )

  assert '<script>' not in rendered
  assert '<img' not in rendered
  assert '&lt;script&gt;t&lt;/script&gt;' in rendered
  assert (
      '<span class="subtitle">'
      '&lt;img src=x onerror=&quot;alert(1)&quot;&gt; &amp; more'
      '</span>'
  ) in rendered


def test_tool_and_tool_response_as_html_escapes_payloads():
  tool = dialog.Tool({
      'name': 'tool_<script>',
      'inputSchema': {
          'type': 'object',
          'properties': {'<img src=x>': {'type': 'string'}},
      },
  })
  tool_html = tool.as_html()
  assert '<script>' not in tool_html
  assert '<img' not in tool_html
  assert '&lt;script&gt;' in tool_html
  assert '&lt;img src=x&gt;' in tool_html

  response = dialog.ToolResponse(
      mcp.types.CallToolResult(
          name='resp_<svg>',
          structuredContent={
              'output': '<img src=x onerror=alert(1)>',
              'quote': 'a"b',
          },
          content=[],
      )
  )
  resp_html = response.as_html()
  assert '<svg>' not in resp_html
  assert '<img' not in resp_html
  assert '&lt;svg&gt;' in resp_html
  assert '&lt;img src=x onerror=alert(1)&gt;' in resp_html
  assert 'a&quot;b' in resp_html

  call = dialog.ToolCall({
      'name': 'call_<script>',
      'arguments': {'arg_<img/>': '<img src=x onerror="alert(1)">'},
  })
  call_html = call.as_html()
  assert '<script>' not in call_html
  assert '<img' not in call_html
  assert '&lt;script&gt;' in call_html
  assert '&lt;img src=x onerror=&quot;alert(1)&quot;&gt;' in call_html


def test_icon_and_collapsible_escape_attributes():
  icon = html_helper.Icon(emoji='<script>', tooltip='" onclick="alert(1)')
  icon_html = icon.as_html()
  assert '<script>' not in icon_html
  assert 'onclick="alert(1)' not in icon_html
  assert '&lt;script&gt;' in icon_html
  assert '&quot; onclick=&quot;alert(1)' in icon_html

  details_html = html_helper.collapsible(
      summary='title',
      content='body',
      class_='bad" onclick="alert(1)',
  )
  assert 'onclick="alert(1)' not in details_html
  assert 'class="bad&quot; onclick=&quot;alert(1)"' in details_html
