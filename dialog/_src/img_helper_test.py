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

import base64
import io
import pathlib

import dialog
import numpy as np
import PIL.Image
import pytest


def test_adapter_image(tmp_path: pathlib.Path):
  img = PIL.Image.new('RGB', (100, 100), color='black')

  as_bytes = io.BytesIO()
  img.save(as_bytes, format='JPEG')
  raw_bytes = as_bytes.getvalue()

  img_path = tmp_path / 'img.jpg'
  img_path.write_bytes(raw_bytes)

  img_pil = dialog.Image(img)
  img_np = dialog.Image(np.asarray(img))
  img_bytes = dialog.Image(raw_bytes)
  img_path = dialog.Image(img_path)

  _assert_equal(img_pil, img_np)
  _assert_equal(img_pil, img_bytes)
  _assert_equal(img_pil, img_path)


def _assert_equal(
    img_1: dialog.Image,
    img_2: dialog.Image,
) -> None:
  assert img_1.as_text() == img_2.as_text()


@pytest.mark.parametrize(
    'mode, size',
    [
        ('RGBA', (100, 100)),  # In-memory image with alpha.
        ('LA', (100, 100)),
        ('P', (100, 100)),
        ('I;16', (100, 100)),
        ('RGBA', (900, 1600)),  # Taller than `_MAX_HEIGHT_PX`: gets resized.
        ('P', (100, 1000)),
    ],
)
def test_html_src_non_rgb_modes(mode: str, size: tuple[int, int]):
  img = PIL.Image.new(mode, size)
  html_src = dialog.Image(img).data.html_src
  mime_type, _ = html_src.removeprefix('data:').split(';', 1)
  assert mime_type in ('image/png', 'image/jpeg')
  _assert_html_src_is_decodable(html_src)


@pytest.mark.parametrize('height', [100, 1600])
def test_html_src_png_file_with_alpha(tmp_path: pathlib.Path, height: int):
  img = PIL.Image.new('RGBA', (900, height), color=(255, 0, 0, 128))
  img_path = tmp_path / 'screenshot.png'
  img.save(img_path)

  html_src = dialog.Image(img_path).data.html_src
  # Transparency is kept, so the image is still served as PNG, even after the
  # resize.
  assert html_src.startswith('data:image/png;base64,')
  decoded = _assert_html_src_is_decodable(html_src)
  assert decoded.mode == 'RGBA'
  assert decoded.height == min(height, 700)

  # Html rendering of the turn works.
  assert (
      '<img src="data:image/png'
      in dialog.User(dialog.Image(img_path)).as_html()
  )


def _assert_html_src_is_decodable(html_src: str) -> PIL.Image.Image:
  _, b64 = html_src.split('base64,', 1)
  decoded = PIL.Image.open(io.BytesIO(base64.b64decode(b64)))
  decoded.load()
  return decoded
