from dataclasses import dataclass, field
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Set, Tuple

FALLBACK_WORDS: List[str] = [
    "apple", "elephant", "tiger", "rabbit", "tree", "eagle", "earth", "horse",
    "egg", "goat", "train", "night", "table", "energy", "yellow", "water",
    "river", "rose", "ear", "road", "dog", "game", "end", "door", "orange",
    "echo", "ocean", "note", "enter", "ring", "girl", "lion", "nest", "top",
    "panda", "ant", "toy", "yarn", "nut", "tea", "air", "rain", "nestle",
    "ember", "ruby", "yak", "kiwi", "ice", "elf", "fox", "xylophone", "envy",
]


@dataclass
class TurnRecord:
    actor: str       # "CPU" | "USER"
    word: str
    valid: bool
    reason: str
    timestamp: str


@dataclass
class ShiritoriGame:
    mode: str = "VS_CPU"               # "VS_CPU" | "ENDLESS"
    difficulty: str = "Normal"         # "Easy" | "Normal" | "Hard"
    min_length: int = 2
    time_limit_sec: Optional[int] = 120
    dictionary: Set[str] = field(default_factory=set)

    status: str = "IDLE"               # "IDLE" | "PLAYING" | "GAMEOVER"
    winner: Optional[str] = None       # "USER" | "CPU" | "ENDLESS_DONE" | None
    end_reason: str = ""
    required_char: Optional[str] = None
    used_words: Set[str] = field(default_factory=set)
    history: List[TurnRecord] = field(default_factory=list)
    score: int = 0
    total_chars: int = 0
    started_at: Optional[float] = None
    last_feedback: str = ""
    last_feedback_ok: bool = True

    def load_dictionary(self, path: str = "data/words_en.txt") -> int:
        p = Path(path)
        words: Set[str] = set()
        if p.exists():
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                w = line.strip().lower()
                if w.isalpha() and len(w) >= 2:
                    words.add(w)
        if not words:
            words = set(FALLBACK_WORDS)
        self.dictionary = words
        return len(self.dictionary)

    def start_game(
        self,
        mode: Optional[str] = None,
        difficulty: Optional[str] = None,
        time_limit_sec: Optional[int] = None,
        starter_word: Optional[str] = None,
    ) -> None:
        if not self.dictionary:
            self.load_dictionary()
        if mode is not None:
            self.mode = mode
        if difficulty is not None:
            self.difficulty = difficulty
        self.time_limit_sec = time_limit_sec

        self.status = "PLAYING"
        self.winner = None
        self.end_reason = ""
        self.used_words.clear()
        self.history.clear()
        self.score = 0
        self.total_chars = 0
        self.started_at = time.monotonic()

        if self.mode == "VS_CPU":
            seed = starter_word.lower() if starter_word else random.choice(["apple", "river", "table", "eagle"])
            self.used_words.add(seed)
            self.required_char = seed[-1]
            self.history.append(
                TurnRecord("CPU", seed, True, "開始ワード", time.strftime("%H:%M:%S"))
            )
            self.last_feedback = f"CPU: {seed} → 「{self.required_char.upper()}」で始まる単語を入力してください。"
            self.last_feedback_ok = True
        else:
            self.required_char = None
            self.last_feedback = "エンドレス練習開始！任意の英単語を入力してください。"
            self.last_feedback_ok = True

    def remaining_seconds(self) -> Optional[float]:
        if self.status != "PLAYING" or self.time_limit_sec is None or self.started_at is None:
            return None
        rem = self.time_limit_sec - (time.monotonic() - self.started_at)
        if rem <= 0.0:
            self.finish_game("CPU" if self.mode == "VS_CPU" else "ENDLESS_DONE", "制限時間切れ")
            return 0.0
        return rem

    def finish_game(self, winner: str, reason: str) -> None:
        self.status = "GAMEOVER"
        self.winner = winner
        self.end_reason = reason
        self.last_feedback = f"ゲーム終了: {reason}"
        self.last_feedback_ok = False

    def validate_user_word(self, word: str) -> Tuple[bool, str]:
        w = word.strip().lower()
        if not w.isalpha():
            return False, "英字のみ入力してください。"
        if len(w) < self.min_length:
            return False, f"{self.min_length}文字以上で入力してください。"
        if self.required_char and not w.startswith(self.required_char):
            return False, f"「{self.required_char.upper()}」から始まる単語が必要です。"
        if w in self.used_words:
            return False, f"「{w}」は既に使用済みです。"
        if self.dictionary and w not in self.dictionary:
            return False, f"「{w}」は内蔵辞書に登録されていません。"
        return True, "OK"

    def _pick_cpu_word(self, start_char: str) -> Optional[str]:
        candidates = [
            w for w in self.dictionary
            if w.startswith(start_char) and w not in self.used_words and len(w) >= self.min_length
        ]
        if not candidates:
            return None

        if self.difficulty == "Easy":
            # 短い単語を優先
            candidates.sort(key=len)
            pool = candidates[: max(1, len(candidates) // 2)]
            return random.choice(pool)
        if self.difficulty == "Hard":
            # 相手が返しにくい末尾文字（x, z, q, j, y, k 等）を優先
            tricky = set("xzqjyk")
            hard_pool = [w for w in candidates if w[-1] in tricky]
            if hard_pool:
                return random.choice(hard_pool)
            candidates.sort(key=len, reverse=True)
            return random.choice(candidates[: max(1, len(candidates) // 3)])
        return random.choice(candidates)

    def submit_user_word(self, word: str) -> Dict[str, object]:
        self.remaining_seconds()
        if self.status != "PLAYING":
            return {"accepted": False, "message": "ゲームが進行中ではありません。"}

        w = word.strip().lower()
        ok, reason = self.validate_user_word(w)
        now_str = time.strftime("%H:%M:%S")
        if not ok:
            self.history.append(TurnRecord("USER", w, False, reason, now_str))
            self.last_feedback = f"NG ({w}): {reason}"
            self.last_feedback_ok = False
            return {"accepted": False, "message": self.last_feedback}

        self.used_words.add(w)
        self.score += 1
        self.total_chars += len(w)
        self.history.append(TurnRecord("USER", w, True, "採用", now_str))
        next_char = w[-1]
        self.required_char = next_char

        if self.mode == "ENDLESS":
            self.last_feedback = f"OK! 「{w}」を採用 → 次は「{next_char.upper()}」"
            self.last_feedback_ok = True
            return {"accepted": True, "message": self.last_feedback}

        # VS_CPU: CPUの番
        cpu_word = self._pick_cpu_word(next_char)
        if cpu_word is None:
            self.finish_game("USER", f"CPUが「{next_char.upper()}」で始まる単語を出せませんでした")
            return {"accepted": True, "message": self.last_feedback}

        self.used_words.add(cpu_word)
        self.required_char = cpu_word[-1]
        self.history.append(TurnRecord("CPU", cpu_word, True, "応答", now_str))
        self.last_feedback = f"USER: {w} → CPU: {cpu_word}（次は「{self.required_char.upper()}」）"
        self.last_feedback_ok = True
        return {"accepted": True, "message": self.last_feedback}
