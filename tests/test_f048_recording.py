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


def test_f048_eq_parse_and_build():
    # 实机 GET_EQ 回包：05 00 00 00 00 00 00（5段、原声模式、全0dB）
    raw = bytes.fromhex("05 00 00 00 00 00 00")
    st = rec.parse_f048_eq(raw)
    assert st is not None
    assert st.band_count == 5
    assert st.mode == 0
    assert st.mode_label == "原声"
    assert st.bands == (0, 0, 0, 0, 0)

    # 自定义 EQ 含负增益
    custom = rec.build_f048_eq_payload(15, (-6, -2, 0, 3, 6))
    assert len(custom) == 7
    st2 = rec.parse_f048_eq(custom)
    assert st2 is not None
    assert st2.mode == 15
    assert st2.mode_label == "自定义"
    assert st2.bands == (-6, -2, 0, 3, 6)


def test_f048_keys_parse_and_protocol_frames():
    from fiil_protocol import FiilProtocol

    # 模拟 30 字节 GET_KEY 回包（10组 [keyId, len=1, action]）
    triples = [
        (1, 1, 7),  # 左单击 = 播放/暂停
        (2, 1, 7),  # 右单击 = 播放/暂停
        (3, 1, 3),  # 左双击 = 上一首
        (4, 1, 4),  # 右双击 = 下一首
        (5, 1, 2),  # 左三击 = 语音助手
        (6, 1, 8),  # 右三击 = 低延时
        (7, 1, 6),
        (8, 1, 5),
        (9, 1, 0),
        (10, 1, 0),
    ]
    payload = b"".join(bytes(t) for t in triples)
    keys = rec.parse_f048_keys(payload)
    assert keys == {1: 7, 2: 7, 3: 3, 4: 4, 5: 2, 6: 8, 7: 6, 8: 5}

    proto = FiilProtocol()
    # SET_KEY: cid=34(0x22), cmd=3(左双击), payload=[4](下一首)
    f_key = proto.set_key(3, 4)
    assert f_key == bytes.fromhex("00 22 01 00 03 03 01 04")
    # SET_EQ_RAW: cid=32(0x20), cmd=0, 7B payload
    f_eq = proto.set_eq_raw(rec.build_f048_eq_payload(8, (0, 0, 0, 0, 0)))
    assert f_eq[1:5] == bytes([0x20, 0x01, 0x00, 0x07])
    assert f_eq[5:] == bytes([0x05, 0x08, 0, 0, 0, 0, 0])
    # MEDIA & RESET
    assert proto.set_media_play()[1:] == bytes.fromhex("21 01 00 02 02 00")
    assert proto.set_media_pause()[1:] == bytes.fromhex("21 01 00 02 03 00")
    assert proto.set_volume_up()[1:] == bytes.fromhex("21 01 00 03 01 01 01")
    assert proto.set_volume_down()[1:] == bytes.fromhex("21 01 00 03 01 01 00")
    assert proto.set_reset()[1:] == bytes.fromhex("24 01 00 00")


if __name__ == "__main__":
    test_wrap_and_extract_55aa_mixed_with_mate()
    test_parse_record_surplus()
    test_parse_file_list_response_and_download_req()
    test_raw_opus_to_ogg_structure()
    test_f048_eq_parse_and_build()
    test_f048_keys_parse_and_protocol_frames()
    print("ALL F048 RECORDING TESTS PASSED!")
