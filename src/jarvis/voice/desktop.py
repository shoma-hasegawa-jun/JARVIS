"""Local push-to-talk workbench; no cloud model, automatic recording, or transcript persistence.

Run from the repository root: python -m jarvis.voice.desktop
Windows MCI is used as a dependency-free prototype capture backend. It is a legacy API;
device compatibility must be checked on the owner's machine before claiming acceptance.
"""

from __future__ import annotations

import ctypes
import os
import queue
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path

from jarvis.policy.broker import ActionProposal, ActionRule, OwnerApprovalChannel, PolicyBroker, RiskTier


class Recorder:
    """Open a microphone only after a one-use approval bound to this bounded recording."""

    def __init__(self, policy: PolicyBroker, command: Callable[[str], None] | None = None) -> None:
        self.policy = policy
        self.command = command or self._native
        self.active = False

    @staticmethod
    def _native(command: str) -> None:
        if os.name != "nt":
            raise RuntimeError("Windows is required")
        dll = ctypes.WinDLL("winmm")
        send = dll.mciSendStringW
        send.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint, ctypes.c_void_p]
        send.restype = ctypes.c_uint
        code = send(command, None, 0, None)
        if code:
            raise RuntimeError(f"Microphone command failed (MCI {code}); check Windows microphone permissions")

    def start(self, proposal: ActionProposal, approval: object) -> None:
        from jarvis.policy.broker import Approval

        if self.active:
            raise RuntimeError("already recording")
        if proposal.action != "voice.microphone" or proposal.target != "push-to-talk" or proposal.params != {"max_seconds": 30}:
            raise ValueError("invalid recording scope")
        if not isinstance(approval, Approval):
            raise TypeError("owner approval required")
        self.policy.authorize(proposal, approval)
        self.command("open new type waveaudio alias jarvis_capture")
        self.active = True
        try:
            self.command("set jarvis_capture time format milliseconds format tag pcm bitspersample 16 channels 1 samplespersec 16000 bytespersec 32000 alignment 2")
            self.command("record jarvis_capture to 30000")
        except Exception:
            self.close()
            raise

    def save(self, path: Path) -> None:
        if not self.active:
            raise RuntimeError("not recording")
        resolved = path.resolve()
        if Path("var").resolve() not in resolved.parents or '"' in str(resolved):
            raise ValueError("recording must be under var")
        try:
            self.command("stop jarvis_capture")
            self.command(f'save jarvis_capture "{resolved}"')
        finally:
            self.close()

    def close(self) -> None:
        if self.active:
            self.command("close jarvis_capture")
            self.active = False


def main() -> None:
    import tkinter as tk
    from tkinter import ttk

    from jarvis.voice.voices import SwitchingTTS, VoiceSelection
    from jarvis.voice.whisper_cpp import WhisperCppASR

    if os.name != "nt":
        raise SystemExit("This prototype requires Windows")
    policy = PolicyBroker()
    # Enable only this interactive process, not the global application policy.
    policy.rules["voice.microphone"] = ActionRule(RiskTier.R2_EXTERNAL, requires_approval=True)
    owner = OwnerApprovalChannel(policy)
    recorder = Recorder(policy)
    window = tk.Tk()
    window.title("JARVIS 音声入口 — ローカル試用版")
    window.geometry("760x580")
    status = tk.StringVar(value="待機中：録音ボタンを押した時だけ、最大30秒録音します")
    ttk.Label(window, text="自由会話AIは接続準備中です。録音→文字起こし／入力文の読み上げを試せます。", wraplength=720).pack(padx=16, pady=12)
    ttk.Label(window, textvariable=status, wraplength=720).pack(padx=16)
    text = tk.Text(window, wrap="word", height=18)
    text.pack(fill="both", expand=True, padx=16, pady=12)
    ttk.Label(window, text="文字は編集できます。音声は処理後に削除、文字と会話履歴は保存しません。", wraplength=720).pack()
    selection = VoiceSelection()
    ttk.Label(window, text=selection.active().credit).pack()
    events: queue.Queue[tuple[str, str]] = queue.Queue()
    busy = False
    timer: str | None = None
    asr: WhisperCppASR | None = None

    def job(work: Callable[[], tuple[str, str]]) -> None:
        nonlocal busy
        busy = True
        record.configure(state="disabled")
        speak.configure(state="disabled")

        def run() -> None:
            try:
                events.put(work())
            except Exception as exc:  # noqa: BLE001 -- GUI boundary must report worker failures.
                events.put(("error", str(exc)))
        threading.Thread(target=run, daemon=True).start()

    def transcribe(path: Path) -> tuple[str, str]:
        nonlocal asr
        try:
            if asr is None:
                asr = WhisperCppASR.fast()
            return "text", asr.transcribe(str(path)).text
        finally:
            path.unlink(missing_ok=True)
            path.parent.rmdir()

    def finish() -> None:
        nonlocal timer
        if timer:
            window.after_cancel(timer)
            timer = None
        root = Path("var/voice/capture")
        root.mkdir(parents=True, exist_ok=True)
        path = Path(tempfile.mkdtemp(prefix="turn-", dir=root)) / "input.wav"
        try:
            recorder.save(path)
        except Exception:
            path.unlink(missing_ok=True)
            path.parent.rmdir()
            raise
        record.configure(text="録音開始（最大30秒）")
        status.set("文字起こし中（初回はモデル検証にも時間がかかります）")
        job(lambda: transcribe(path))

    def toggle() -> None:
        nonlocal timer
        try:
            if recorder.active:
                finish()
            else:
                proposal = ActionProposal("voice.microphone", "push-to-talk", {"max_seconds": 30})
                recorder.start(proposal, owner.approve(proposal))  # explicit owner button press
                speak.configure(state="disabled")
                record.configure(text="録音終了して文字起こし")
                status.set("● 録音中 — もう一度押すと終了／30秒で自動終了")
                timer = window.after(30000, toggle)
        except Exception as exc:  # noqa: BLE001 -- Keep the owner interface usable on device failure.
            status.set(f"録音できませんでした：{exc}")
            record.configure(text="録音開始（最大30秒）")
            speak.configure(state="normal")

    def say() -> None:
        value = text.get("1.0", "end").strip()
        if not value:
            return
        if len(value) > 2000:
            status.set("読み上げは2000文字以内にしてください")
            return
        status.set("読み上げを準備中（VOICEVOXが起動している必要があります）")

        def play() -> tuple[str, str]:
            import winsound
            for wav in SwitchingTTS(selection).synthesize(value):
                winsound.PlaySound(wav, winsound.SND_MEMORY)
            return "done", "読み上げ完了"
        job(play)

    buttons = ttk.Frame(window)
    buttons.pack(pady=12)
    record = ttk.Button(buttons, text="録音開始（最大30秒）", command=toggle)
    record.pack(side="left", padx=8)
    speak = ttk.Button(buttons, text="入力文を読み上げる", command=say)
    speak.pack(side="left", padx=8)

    def poll() -> None:
        nonlocal busy
        try:
            kind, value = events.get_nowait()
        except queue.Empty:
            pass
        else:
            busy = False
            record.configure(state="normal")
            speak.configure(state="normal")
            if kind == "text":
                text.delete("1.0", "end")
                text.insert("1.0", value)
                status.set("文字起こし完了。内容を確認・編集できます。" if value else "音声を認識できませんでした")
            else:
                status.set(value)
        window.after(100, poll)

    def close() -> None:
        if busy:
            status.set("処理完了後に閉じてください（録音データの後処理を待っています）")
            return
        try:
            recorder.close()
        finally:
            window.destroy()
    window.protocol("WM_DELETE_WINDOW", close)
    poll()
    window.mainloop()


if __name__ == "__main__":
    main()
