"""FIIL GS Links (F048) 板载录音、存储管理与 Raw Opus 解码模块（实验版）。

全部协议细节均反编译核验自原厂 `fiilplus.apk`：
- Mate 录音管理指令：`com.fengeek.main.i.d.e` (`FIILF048Command.java`)
- 0x55AA 封装与内层帧：`o/g.java`、`b/c.java`、`s/c.java`、`l/a.java`、`a/a.java`
- Raw Opus 解码参数：`com.feek002.opuslib.c` (`OpusDecodePcm.java`)
  -> 16000 Hz / Mono / 固定 40 bytes/帧 (每帧 320 samples = 20ms, 16kbps CBR)
"""

from __future__ import annotations

import shutil
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path

# ----------------------------------------------------------------------------
# 常量定义
# ----------------------------------------------------------------------------

HEADER_55AA = b"\x55\xAA"
TAIL_A55A = b"\xA5\x5A"

CMD_TYPE_INIT = 0x4F   # 79: 0x55AA 通道初始化握手
CMD_TYPE_AUDIO = 0x48  # 72: 录音控制、文件列表、分包下载

SUB_START_RECORD = 0x00     # 0
SUB_STOP_RECORD = 0x02      # 2
SUB_DOWNLOAD_REQ = 0x14     # 20
SUB_DOWNLOAD_START = 0x15   # 21
SUB_DOWNLOAD_END = 0x16     # 22
SUB_DOWNLOAD_END_ACK = 0x17 # 23
SUB_AUDIO_STREAM = 0x18     # 24
SUB_FILE_LIST_REQ = 0x1E    # 30
SUB_FILE_LIST_RESP = 0x1F   # 31
SUB_FILE_DATA = 0x20        # 32
SUB_FILE_DATA_ACK = 0x21    # 33

OPUS_FRAME_BYTES = 40
OPUS_SAMPLE_RATE = 16000
OPUS_FRAME_SAMPLES_16K = 320
OPUS_FRAME_SAMPLES_48K = 960  # Ogg Opus granule position 固定按 48kHz 计

# ----------------------------------------------------------------------------
# F048 官方配置常量（反编译自 F048StyleFragment / F048SetFragment / F48RecordingSettingActivity）
# ----------------------------------------------------------------------------

#: F048 EQ 模式编号 -> 官方中文名（values-zh/arrays.xml preset_sound_name + F048StyleFragment）
F048_EQ_MODES: dict[int, str] = {
    0: "原声",
    1: "低音",
    2: "高音",
    3: "怀旧",
    4: "爵士",
    5: "轻柔",
    6: "剧院",
    7: "金属",
    8: "流行",
    9: "R&B",
    10: "舞曲",
    11: "摇滚",
    12: "电子",
    13: "重低",
    14: "律动",
    15: "自定义",
}

#: F048 自定义 5 段 EQ 频点（res/values/arrays.xml f045_customize_eq）
F048_EQ_BANDS: tuple[str, ...] = ("63Hz", "250Hz", "1kHz", "4kHz", "8kHz")

#: F048 触控按键动作表（F45SelectOperateDialog + values/arrays.xml f45_select_operate_ear）
F048_KEY_ACTIONS: dict[int, str] = {
    0: "无操作",
    2: "语音助手",
    3: "上一首",
    4: "下一首",
    5: "音量加",
    6: "音量减",
    7: "播放/暂停",
    8: "低延时",
}

#: F048 可自定义手势槽位：(key_index, 标签, GET_KEY 30字节回包中的偏移)
F048_KEY_SLOTS: tuple[tuple[int, str, int], ...] = (
    (1, "左耳 · 单击", 2),
    (3, "左耳 · 双击", 8),
    (5, "左耳 · 三击", 14),
    (2, "右耳 · 单击", 5),
    (4, "右耳 · 双击", 11),
    (6, "右耳 · 三击", 17),
)

#: F048 AI 录音存储模式（F48RecordingSettingActivity）
F048_STORAGE_MODES: dict[int, str] = {
    0: "自动选择",
    1: "耳机存储",
}


@dataclass
class F048EqState:
    """F048 7 字节 EQ 状态：[band_count(=5), mode(0..15), b0..b4(int8)]。"""

    band_count: int
    mode: int
    bands: tuple[int, int, int, int, int]

    @property
    def mode_label(self) -> str:
        return F048_EQ_MODES.get(self.mode, f"未知({self.mode})")

    def to_bytes(self) -> bytes:
        return bytes([self.band_count & 0xFF, self.mode & 0xFF]) + bytes(
            b & 0xFF for b in self.bands
        )


def parse_f048_eq(payload: bytes) -> F048EqState | None:
    """解析 F048 GET_EQ(cmd=4) 7 字节回包（F048StyleFragment.b.onRead）。"""
    if len(payload) < 7:
        return None
    band_count = payload[0]
    mode = payload[1]
    bands = tuple(struct.unpack_from("5b", payload, 2))
    return F048EqState(band_count=band_count, mode=mode, bands=bands)  # type: ignore[arg-type]


def build_f048_eq_payload(
    mode: int,
    bands: tuple[int, int, int, int, int] = (0, 0, 0, 0, 0),
    band_count: int = 5,
) -> bytes:
    """构造 F048 SET_EQ(cid=32) 的 7 字节 payload。"""
    if len(bands) != 5:
        raise ValueError("F048 EQ 必须包含 5 个频段增益")
    clamped = [max(-12, min(12, int(v))) & 0xFF for v in bands]
    return bytes([band_count & 0xFF, mode & 0xFF, *clamped])


def parse_f048_keys(payload: bytes) -> dict[int, int] | None:
    """解析 F048 GET_KEY(cmd=5) 30 字节回包，返回 {key_index(1..8): action_id}。"""
    if len(payload) < 24:
        return None
    # 实机回包格式与 F048SetFragment.a.onRead 一致：
    # 每 3 字节一组 [keyId, len=1, action]，偏移 2/5/8/11/14/17/20/23 对应 key 1..8
    out: dict[int, int] = {}
    for key_index, _label, offset in F048_KEY_SLOTS:
        out[key_index] = payload[offset]
    out[7] = payload[20]
    out[8] = payload[23]
    return out


@dataclass
class DeviceAudioFile:
    """耳机板载 Flash 中的单条录音元数据（对应 com.startburst.sdk.resp.DeviceAudioFile）。"""

    name: str
    file_size: int
    file_type: int
    file_id: bytes
    ear_channel: int  # 1=左耳 / 2=右耳（或主/副耳通道号）

    @property
    def ear_label(self) -> str:
        return "左耳" if self.ear_channel == 1 else ("右耳" if self.ear_channel == 2 else f"通道{self.ear_channel}")

    @property
    def estimated_seconds(self) -> float:
        # 40 bytes = 20ms => 2000 bytes/sec
        return self.file_size / 2000.0 if self.file_size > 0 else 0.0

    def display_line(self) -> str:
        mins, secs = divmod(int(round(self.estimated_seconds)), 60)
        kb = self.file_size / 1024.0
        return f"[{self.ear_label}] {self.name}  ({kb:.1f} KB · 约 {mins:02d}:{secs:02d})"


@dataclass
class InnerFrame:
    """0x55AA 解包后的内层协议帧（对应 e/e.java + e/f.java）。"""

    flags: int
    msg_id: int
    cmd_type: int
    payload: bytes
    is_split: bool = False
    frame_total: int = 1
    frame_seq: int = 0


# ----------------------------------------------------------------------------
# 外层 0x55AA ... A5 5A 封装与流式剥离
# ----------------------------------------------------------------------------


def wrap_55aa(inner: bytes) -> bytes:
    """按 FIILF048Command.setDouBao 封装：55 AA 00 LEN_LO LEN_HI <inner> A5 5A。"""
    length = len(inner)
    return (
        HEADER_55AA
        + bytes([0x00, length & 0xFF, (length >> 8) & 0xFF])
        + inner
        + TAIL_A55A
    )


def extract_55aa_from_buffer(buf: bytes) -> tuple[list[bytes], bytes]:
    """从混合 ff18 字节流中剥离完整的 55 AA ... A5 5A 帧。

    返回 (inner_frames, remaining_non_55aa_bytes)。
    若缓冲区末尾存在尚未收齐的半包 55 AA 帧，则保留在 remaining 中等待下次 notify。
    """
    inners: list[bytes] = []
    out = bytearray()
    pos = 0
    n = len(buf)
    while pos < n:
        if pos + 2 <= n and buf[pos] == 0x55 and buf[pos + 1] == 0xAA:
            if pos + 5 > n:
                out.extend(buf[pos:])
                break
            plen = buf[pos + 3] | (buf[pos + 4] << 8)
            total = 5 + plen + 2
            if plen > 4096:
                # 明显非法长度，按普通字节跳过 1 字节重同步
                out.append(buf[pos])
                pos += 1
                continue
            if pos + total > n:
                # 半包，保留剩余全部字节等下次拼接
                out.extend(buf[pos:])
                break
            if buf[pos + 5 + plen : pos + total] == TAIL_A55A:
                inners.append(buf[pos + 5 : pos + 5 + plen])
                pos += total
                continue
            # 尾部不匹配 A5 5A，按重同步处理
            out.append(buf[pos])
            pos += 1
        else:
            out.append(buf[pos])
            pos += 1
    return inners, bytes(out)


# ----------------------------------------------------------------------------
# 内层帧编解码（b/c.java + s/c.java + l/a.java）
# ----------------------------------------------------------------------------


def build_inner_frame(cmd_type: int, payload: bytes, msg_id: int) -> bytes:
    """构造未分包内层帧：[0x00][msgId_LE(2B)][cmdType(1B)][payload]。"""
    return bytes([0x00]) + struct.pack("<H", msg_id & 0xFFFF) + bytes([cmd_type & 0xFF]) + payload


def parse_inner_frame(inner: bytes) -> InnerFrame | None:
    """解析 0x55AA 内层帧（支持未分包与分包帧）。"""
    if len(inner) < 4:
        return None
    flags = inner[0]
    is_split = (flags & 0x01) == 1
    msg_id = struct.unpack_from("<H", inner, 1)[0]
    if not is_split:
        cmd_type = inner[3]
        payload = inner[4:]
        return InnerFrame(flags=flags, msg_id=msg_id, cmd_type=cmd_type, payload=payload)
    # 分包帧：[flags][msgId(2B)][frameTotal-1(1B)][frameSeq(1B)][(cmdType if seq==0)][chunk]
    if len(inner) < 5:
        return None
    frame_total = inner[3] + 1
    frame_seq = inner[4]
    if frame_seq == 0:
        if len(inner) < 6:
            return None
        cmd_type = inner[5]
        payload = inner[6:]
    else:
        cmd_type = -1
        payload = inner[5:]
    return InnerFrame(
        flags=flags,
        msg_id=msg_id,
        cmd_type=cmd_type,
        payload=payload,
        is_split=True,
        frame_total=frame_total,
        frame_seq=frame_seq,
    )


class SplitReassembler:
    """重组 0x55AA 协议中的分包消息（对应 b/f.java）。"""

    def __init__(self) -> None:
        self._groups: dict[int, dict[int, bytes]] = {}
        self._cmd_types: dict[int, int] = {}
        self._totals: dict[int, int] = {}

    def feed(self, frame: InnerFrame) -> InnerFrame | None:
        if not frame.is_split:
            return frame
        mid = frame.msg_id
        self._groups.setdefault(mid, {})[frame.frame_seq] = frame.payload
        self._totals[mid] = frame.frame_total
        if frame.frame_seq == 0 and frame.cmd_type >= 0:
            self._cmd_types[mid] = frame.cmd_type
        parts = self._groups[mid]
        total = self._totals[mid]
        if len(parts) < total:
            return None
        merged = b"".join(parts[i] for i in range(total) if i in parts)
        cmd_type = self._cmd_types.pop(mid, -1)
        self._groups.pop(mid, None)
        self._totals.pop(mid, None)
        return InnerFrame(flags=0, msg_id=mid, cmd_type=cmd_type, payload=merged)

    def clear(self) -> None:
        self._groups.clear()
        self._cmd_types.clear()
        self._totals.clear()


# ----------------------------------------------------------------------------
# F048 录音指令构造与响应解析
# ----------------------------------------------------------------------------


def build_55aa_handshake(msg_id: int) -> bytes:
    """0x55AA 通道初始化握手（b/c.java:155 -> cmdType=79, payload=00 00）。"""
    return wrap_55aa(build_inner_frame(CMD_TYPE_INIT, b"\x00\x00", msg_id))


def build_start_device_record(msg_id: int) -> bytes:
    """触发耳机板载内录（o/g.java:576 -> cmdType=72, payload=00 00）。"""
    return wrap_55aa(build_inner_frame(CMD_TYPE_AUDIO, bytes([SUB_START_RECORD, 0x00]), msg_id))


def build_stop_device_record(msg_id: int) -> bytes:
    """停止耳机板载内录（o/g.java:587 -> cmdType=72, payload=02 00）。"""
    return wrap_55aa(build_inner_frame(CMD_TYPE_AUDIO, bytes([SUB_STOP_RECORD, 0x00]), msg_id))


def build_get_file_list(ear_channel: int, msg_id: int) -> bytes:
    """获取左/右耳文件列表（o/g.java:500 -> cmdType=72, payload=1E 00 <earChannel>）。"""
    return wrap_55aa(
        build_inner_frame(CMD_TYPE_AUDIO, bytes([SUB_FILE_LIST_REQ, 0x00, ear_channel & 0xFF]), msg_id)
    )


def build_download_file(audio_file: DeviceAudioFile, msg_id: int) -> bytes:
    """请求分包下载单条录音（o/g.java:473 -> cmdType=72, payload=14 00 <03|04> <type> <len> <id>）。"""
    ch_code = 0x03 if audio_file.ear_channel == 1 else 0x04
    id_bytes = audio_file.file_id if audio_file.file_type == 1 else audio_file.name.encode("utf-8")
    payload = bytes([SUB_DOWNLOAD_REQ, 0x00, ch_code, audio_file.file_type & 0xFF, len(id_bytes) & 0xFF]) + id_bytes
    return wrap_55aa(build_inner_frame(CMD_TYPE_AUDIO, payload, msg_id))


def build_download_chunk_ack(msg_id: int, pkg_seq_bytes: bytes) -> bytes:
    """每收到一包 0x20 音频数据后回复 ACK（a/a.java:301 -> 21 00 <pkgSeq_2B>）。"""
    return wrap_55aa(build_inner_frame(CMD_TYPE_AUDIO, bytes([SUB_FILE_DATA_ACK, 0x00]) + pkg_seq_bytes[:2], msg_id))


def build_download_end_ack(msg_id: int) -> bytes:
    """收到 0x16 下载结束帧后回复 ACK（a/a.java:332 -> 17 00）。"""
    return wrap_55aa(build_inner_frame(CMD_TYPE_AUDIO, bytes([SUB_DOWNLOAD_END_ACK, 0x00]), msg_id))


def parse_record_surplus(payload: bytes) -> tuple[int, int, int, int] | None:
    """解析 Mate cid=3, cmd=2 剩余录音空间（F048HomeFragment.java:1026）。

    返回 (left_bytes, right_bytes, left_minutes, right_minutes)。
    """
    if len(payload) < 8:
        return None
    left_bytes = struct.unpack_from(">I", payload, 0)[0]
    right_bytes = struct.unpack_from(">I", payload, 4)[0]
    return left_bytes, right_bytes, (left_bytes // 2048) // 60, (right_bytes // 2048) // 60


def parse_file_list_response(payload: bytes) -> tuple[int, int, list[DeviceAudioFile]]:
    """解析 subCmd=0x1F(31) 文件列表回包（a/a.java:215-272）。

    返回 (status, total_bytes, files)。status == 0 表示成功。
    """
    if len(payload) < 10 or payload[0] != SUB_FILE_LIST_RESP:
        return -1, 0, []
    status = payload[1]
    if status != 0:
        return status, 0, []
    ear_channel = payload[2]
    total_size = struct.unpack_from("<I", payload, 3)[0]
    file_type = payload[7]
    count = struct.unpack_from("<H", payload, 8)[0]

    files: list[DeviceAudioFile] = []
    pos = 10
    for _ in range(count):
        if pos >= len(payload):
            break
        name_len = payload[pos]
        pos += 1
        if pos + name_len + 4 > len(payload):
            break
        raw_id = payload[pos : pos + name_len]
        pos += name_len
        fsize = struct.unpack_from("<I", payload, pos)[0]
        pos += 4
        if file_type == 1 and len(raw_id) >= 4:
            name = f"{struct.unpack_from('<I', raw_id, 0)[0]:08x}"
        else:
            name = raw_id.decode("utf-8", errors="replace")
        files.append(
            DeviceAudioFile(
                name=name,
                file_size=fsize,
                file_type=file_type,
                file_id=raw_id,
                ear_channel=ear_channel,
            )
        )
    return 0, total_size, files


def parse_download_chunk(payload: bytes) -> tuple[bytes, int, bytes] | None:
    """解析 subCmd=0x20(32) 音频数据包（a/a.java:274-302）。

    返回 (pkg_seq_bytes_2B, flag_uint16, opus_data)。
    """
    if len(payload) < 5 or payload[0] != SUB_FILE_DATA:
        return None
    pkg_seq_bytes = payload[1:3]
    flag = struct.unpack_from("<H", payload, 3)[0]
    opus_data = payload[5:]
    return pkg_seq_bytes, flag, opus_data


# ----------------------------------------------------------------------------
# 纯 Python Raw Opus (16kHz / Mono / 40B/帧) -> Ogg Opus (.ogg) & WAV (.wav)
# ----------------------------------------------------------------------------

def _ogg_crc32(data: bytes) -> int:
    """Ogg 容器标准 CRC32（多项式 0x04C11DB7，非反转，初值 0，无终异或）。"""
    crc = 0
    for b in data:
        crc ^= b << 24
        for _ in range(8):
            if crc & 0x80000000:
                crc = ((crc << 1) ^ 0x04C11DB7) & 0xFFFFFFFF
            else:
                crc = (crc << 1) & 0xFFFFFFFF
    return crc


def _ogg_page(
    header_type: int,
    granule_pos: int,
    serial: int,
    seq: int,
    packets: list[bytes],
) -> bytes:
    lacing = bytearray()
    body = bytearray()
    for pkt in packets:
        rem = len(pkt)
        while rem >= 255:
            lacing.append(255)
            rem -= 255
        lacing.append(rem)
        body.extend(pkt)
    header = struct.pack(
        "<4sBBqIIIB",
        b"OggS",
        0,
        header_type,
        granule_pos,
        serial,
        seq,
        0,  # CRC placeholder
        len(lacing),
    )
    page = bytearray(header)
    page.extend(lacing)
    page.extend(body)
    crc = _ogg_crc32(bytes(page))
    struct.pack_into("<I", page, 22, crc)
    return bytes(page)


def raw_opus_to_ogg(
    raw_opus: bytes,
    frame_bytes: int = OPUS_FRAME_BYTES,
    sample_rate: int = OPUS_SAMPLE_RATE,
    serial: int = 0x46303438,  # "F048"
) -> bytes:
    """将 F048 固定 40 字节/帧的裸 Opus 流封装为标准 RFC 7845 Ogg Opus 文件。"""
    opus_head = struct.pack(
        "<8sBBHIhB",
        b"OpusHead",
        1,            # version
        1,            # channel count (mono)
        312,          # pre-skip (typical 6.5ms @ 48kHz)
        sample_rate,  # input sample rate (16000 Hz)
        0,            # output gain
        0,            # channel mapping family
    )
    vendor = b"fiil-pods-pc-f048"
    opus_tags = b"OpusTags" + struct.pack("<I", len(vendor)) + vendor + struct.pack("<I", 0)

    out = bytearray()
    out.extend(_ogg_page(0x02, 0, serial, 0, [opus_head]))  # BOS
    out.extend(_ogg_page(0x00, 0, serial, 1, [opus_tags]))

    frames = [
        raw_opus[i : i + frame_bytes]
        for i in range(0, (len(raw_opus) // frame_bytes) * frame_bytes, frame_bytes)
    ]
    # 每页打包 50 帧（1 秒），保证 Ogg segment table <= 255 且寻址友好
    page_seq = 2
    granule = 0
    chunk_size = 50
    for idx in range(0, len(frames), chunk_size):
        batch = frames[idx : idx + chunk_size]
        granule += len(batch) * OPUS_FRAME_SAMPLES_48K
        is_last = idx + chunk_size >= len(frames)
        htype = 0x04 if is_last else 0x00  # EOS on last page
        out.extend(_ogg_page(htype, granule, serial, page_seq, batch))
        page_seq += 1
    return bytes(out)


def save_recording_files(
    raw_opus: bytes,
    out_dir: Path,
    base_name: str,
) -> tuple[Path, Path, Path | None]:
    """将拉取的裸 Opus 数据落盘为 `.opus`、`.ogg`，并调用本机 `ffmpeg` 转码为 `.wav`。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(c if c.isalnum() or c in "-_." else "_" for c in base_name)
    opus_path = out_dir / f"{safe_name}.opus"
    ogg_path = out_dir / f"{safe_name}.ogg"
    wav_path = out_dir / f"{safe_name}.wav"

    opus_path.write_bytes(raw_opus)
    ogg_path.write_bytes(raw_opus_to_ogg(raw_opus))

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        proc = subprocess.run(
            [ffmpeg_bin, "-y", "-loglevel", "error", "-i", str(ogg_path), "-ar", "16000", "-ac", "1", str(wav_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and wav_path.exists():
            return opus_path, ogg_path, wav_path
    return opus_path, ogg_path, None
