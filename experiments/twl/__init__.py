"""think-while-listening 横切管线：数据剧本 → 双声道合成 → 评测。

约定（与 moshi-finetune 一致）：双声道 wav 左声道 = 模型，右声道 = 用户；
每个 wav 旁边一个同名 .json，`alignments` = [[词, [起, 止], "SPEAKER_MAIN"], ...]，
本项目的扩展元数据放在同一 json 的 `twl` 键下。
"""

MODEL_CH = 0
USER_CH = 1
MAIN_SPEAKER = "SPEAKER_MAIN"
DEFAULT_SR = 24000  # Mimi 编解码器采样率
