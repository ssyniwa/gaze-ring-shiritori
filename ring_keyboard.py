from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

SECTOR_ORDER: List[int] = [0, 1, 2, 3, 4, 5, 6, 7]
SECTOR_LABELS: Dict[int, str] = {
    0: "N",
    1: "NE",
    2: "E",
    3: "SE",
    4: "S",
    5: "SW",
    6: "W",
    7: "NW",
}

# 第1階層（8方向グループ）
LEVEL1_ITEMS: Dict[int, str] = {
    0: "A-D",
    1: "E-H",
    2: "I-L",
    3: "M-P",
    4: "Q-T",
    5: "U-X",
    6: "Y-Z/0-9",
    7: "CTRL",
}

# 第2階層（グループ展開）
LEVEL2_GROUPS: Dict[int, Dict[int, str]] = {
    0: {0: "A", 1: "B", 2: "C", 3: "D", 4: "", 5: "", 6: "", 7: "BACK"},
    1: {0: "E", 1: "F", 2: "G", 3: "H", 4: "", 5: "", 6: "", 7: "BACK"},
    2: {0: "I", 1: "J", 2: "K", 3: "L", 4: "", 5: "", 6: "", 7: "BACK"},
    3: {0: "M", 1: "N", 2: "O", 3: "P", 4: "", 5: "", 6: "", 7: "BACK"},
    4: {0: "Q", 1: "R", 2: "S", 3: "T", 4: "", 5: "", 6: "", 7: "BACK"},
    5: {0: "U", 1: "V", 2: "W", 3: "X", 4: "", 5: "", 6: "", 7: "BACK"},
    6: {0: "Y", 1: "Z", 2: "0-4", 3: "5-9", 4: "", 5: "", 6: "", 7: "BACK"},
    7: {
        0: "SUBMIT",
        1: "SPACE",
        2: "BACK",
        3: "CLEAR",
        4: "GIVEUP",
        5: "",
        6: "",
        7: "BACK",
    },
}

# 数字サブメニュー（第6グループの 0-4 / 5-9 から遷移）
DIGIT_SUBMENUS: Dict[str, Dict[int, str]] = {
    "0-4": {0: "0", 1: "1", 2: "2", 3: "3", 4: "4", 5: "", 6: "", 7: "BACK"},
    "5-9": {0: "5", 1: "6", 2: "7", 3: "8", 4: "9", 5: "", 6: "", 7: "BACK"},
}


@dataclass
class RingKeyboardState:
    level: int = 1                         # 1: グループ, 2: 文字/CTRL, 3: 数字サブ
    selected_group: Optional[int] = None   # level == 2 のときの親セクター
    digit_sub_key: Optional[str] = None    # level == 3 のときの "0-4" / "5-9"
    input_buffer: str = ""
    submitted_words: List[str] = field(default_factory=list)
    last_action: str = ""

    def get_sectors(self) -> Dict[int, str]:
        if self.level == 1:
            return dict(LEVEL1_ITEMS)
        if self.level == 2 and self.selected_group is not None:
            return dict(LEVEL2_GROUPS.get(self.selected_group, {}))
        if self.level == 3 and self.digit_sub_key in DIGIT_SUBMENUS:
            return dict(DIGIT_SUBMENUS[self.digit_sub_key])
        return dict(LEVEL1_ITEMS)

    def breadcrumb(self) -> str:
        if self.level == 1:
            return "L1: GROUP"
        if self.level == 2 and self.selected_group is not None:
            return f"L2: {LEVEL1_ITEMS[self.selected_group]}"
        if self.level == 3 and self.digit_sub_key:
            return f"L3: {self.digit_sub_key}"
        return "L1: GROUP"

    def apply_sector(self, sector: int) -> Tuple[str, Optional[str]]:
        """
        セクター確定時の遷移処理。
        戻り値: (action_summary, submitted_word_or_None)
        """
        sectors = self.get_sectors()
        token = sectors.get(sector, "")
        if not token:
            self.last_action = f"EMPTY({SECTOR_LABELS.get(sector, sector)})"
            return self.last_action, None

        if self.level == 1:
            if sector == 7:
                # CTRL へ直行
                self.level = 2
                self.selected_group = 7
                self.last_action = "OPEN CTRL"
                return self.last_action, None
            self.level = 2
            self.selected_group = sector
            self.last_action = f"GROUP {token}"
            return self.last_action, None

        # 第2階層 / 第3階層共通コマンド
        if token == "BACK":
            if self.level == 3:
                self.level = 2
                self.digit_sub_key = None
                self.last_action = "BACK -> L2"
            else:
                self.level = 1
                self.selected_group = None
                self.last_action = "BACK -> L1"
            return self.last_action, None

        if token in DIGIT_SUBMENUS:
            self.level = 3
            self.digit_sub_key = token
            self.last_action = f"DIGITS {token}"
            return self.last_action, None

        if token == "SPACE":
            self.input_buffer += " "
            self.last_action = "SPACE"
            return self.last_action, None

        if token == "CLEAR":
            self.input_buffer = ""
            self.level = 1
            self.selected_group = None
            self.digit_sub_key = None
            self.last_action = "CLEAR"
            return self.last_action, None

        if token == "SUBMIT":
            word = self.input_buffer.strip().lower()
            submitted = word if word else None
            if submitted:
                self.submitted_words.append(submitted)
                self.submitted_words = self.submitted_words[-30:]
            self.input_buffer = ""
            self.level = 1
            self.selected_group = None
            self.digit_sub_key = None
            self.last_action = f"SUBMIT:{word}" if word else "SUBMIT(EMPTY)"
            return self.last_action, submitted

        if token == "GIVEUP":
            self.level = 1
            self.selected_group = None
            self.digit_sub_key = None
            self.last_action = "GIVEUP"
            return self.last_action, "__GIVEUP__"

        # 通常文字（A-Z, 0-9）を入力し、第1階層へ戻す
        self.input_buffer += token.lower()
        self.level = 1
        self.selected_group = None
        self.digit_sub_key = None
        self.last_action = f"CHAR:{token}"
        return self.last_action, None

    def backspace_buffer(self) -> None:
        if self.input_buffer:
            self.input_buffer = self.input_buffer[:-1]
            self.last_action = "BS_BUF"
