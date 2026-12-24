"""F048 板载录音协议（0x55AA + Mate 剩余空间 + Raw Opus -> OGG/WAV）离线单元测试。"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import f048_recording as rec


def test_wrap_and_extract_55aa_mixed_with_mate():
    inner1 = rec.build_inner_frame(rec.CMD_TYPE_AUDIO, b"\x1E\x00\x01", msg_id=1)
    frame_55aa = rec.wrap_55aa(inner1)
    assert frame_55aa[:3] == b"\x55\xAA\x00"
    assert frame_55aa[-2:] == b"\xA5\x5A"

    # 模拟 11:45:03.832 实机混包场景：55AA 帧后紧跟 Mate GET_BATTERY 应答帧
    mate_resp = bytes.fromhex("04 27 02 00 05 01 03 5A 5A 46")
    inners, rest = rec.extract_55aa_from_buffer(frame_55aa + mate_resp)
    assert inners == [inner1]
    assert rest == mate_resp

    # 半包测试：先喂前 6 字节，再喂剩余字节
    inners_a, rest_a = rec.extract_55aa_from_buffer(frame_55aa[:6])
    assert inners_a == []
    assert rest_a == frame_55aa[:6]
    inners_b, rest_b = rec.extract_55aa_from_buffer(rest_a + frame_55aa[6:] + mate_resp)
    assert inners_b == [inner1]
    assert rest_b == mate_resp


def test_parse_record_surplus():
    # 左耳 10 分钟 = 10 * 60 * 2048 = 1228800, 右耳 25 分钟 = 3072000
    payload = struct.pack(">II", 10 * 60 * 2048, 25 * 60 * 2048)
    parsed = rec.parse_record_surplus(payload)
    assert parsed == (10 * 60 * 2048, 25 * 60 * 2048, 10, 25)


def test_parse_file_list_response_and_download_req():
    # file_type=1 (4字节 LE ID), 1 条文件, 大小 20000 字节 (10秒)
    fid = struct.pack("<I", 0x1234ABCD)
    payload = (
        bytes([rec.SUB_FILE_LIST_RESP, 0x00, 0x01])
        + struct.pack("<I", 20000)
        + bytes([0x01])
        + struct.pack("<H", 1)
        + bytes([4])
        + fid
        + struct.pack("<I", 20000)
    )
    status, total, files = rec.parse_file_list_response(payload)
    assert status == 0
    assert total == 20000
    assert len(files) == 1
    assert files[0].name == "1234abcd"
    assert files[0].ear_channel == 1
    assert files[0].estimated_seconds == 10.0

    dl = rec.build_download_file(files[0], msg_id=7)
    inners, rest = rec.extract_55aa_from_buffer(dl)
    assert rest == b""
    parsed_inner = rec.parse_inner_frame(inners[0])
    assert parsed_inner is not None
    assert parsed_inner.cmd_type == rec.CMD_TYPE_AUDIO
    assert parsed_inner.payload == bytes([0x14, 0x00, 0x03, 0x01, 0x04]) + fid


def test_raw_opus_to_ogg_structure():
    fake_opus = b"\xFC" + b"\x00" * 39  # 1 frame of 40B
    ogg = rec.raw_opus_to_ogg(fake_opus * 3)
    assert ogg.startswith(b"OggS")
    assert b"OpusHead" in ogg
    assert b"OpusTags" in ogg


if __name__ == "__main__":
    test_wrap_and_extract_55aa_mixed_with_mate()
    test_parse_record_surplus()
    test_parse_file_list_response_and_download_req()
    test_raw_opus_to_ogg_structure()
    print("ALL F048 RECORDING TESTS PASSED!")
