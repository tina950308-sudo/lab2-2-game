import os
import re
import sys
import json
import random
import logging
import argparse

import openai
import tiktoken

logger = logging.getLogger(__name__)
logging.basicConfig(
    format="%(asctime)s - %(funcName)s() - %(message)s",
    datefmt="%Y/%m/%d %H:%M:%S",
    level=logging.INFO,
)


def read_txt(file, write_log=False):
    if write_log:
        logger.info(f"Reading {file}")
    with open(file, "r", encoding="utf8") as f:
        text = f.read()
    if write_log:
        logger.info(f"Read {len(text):,} characters")
    return text


def write_txt(file, text, write_log=False):
    if write_log:
        logger.info(f"Writing {len(text):,} characters to {file}")
    with open(file, "w", encoding="utf8") as f:
        f.write(text)
    if write_log:
        logger.info("Written")
    return


def read_json(file, write_log=False):
    if write_log:
        logger.info(f"Reading {file}")
    with open(file, "r", encoding="utf8") as f:
        data = json.load(f)
    if write_log:
        logger.info(f"Read {len(data):,} objects")
    return data


def write_json(file, data, indent=None, write_log=False):
    if write_log:
        logger.info(f"Writing {len(data):,} objects to {file}")
    with open(file, "w", encoding="utf8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)
    if write_log:
        logger.info("Written")
    return


def parse_json_bool(text, key):
    match = re.search(r"\{.*?\}", text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            value = data.get(key)
            if isinstance(value, bool):
                return value
        except json.JSONDecodeError:
            pass
    logger.info(f"Cannot parse [{key}] from LLM output: {text!r}")
    return None


def pace_lines(lines, prompt_suffix=""):
    for line in lines:
        if not line:
            continue
        for para in str(line).split("\n"):
            para = para.strip()
            if para:
                input(f"\n{para}{prompt_suffix}")


def pace_text(text, prompt_suffix=""):
    for para in str(text).split("\n"):
        para = para.strip()
        if para:
            input(f"\n{para}{prompt_suffix}")


class Config:
    def __init__(self, config_file):
        data = read_json(config_file)
        self.model = data.get("model", "gpt-4o-mini")
        self.review_model = data.get("review_model", self.model)
        self.state_dir = os.path.join(*data.get("state_dir", ["state"]))
        self.output_dir = os.path.join(*data.get("output_dir", ["output"]))

        os.makedirs(self.state_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)
        return


class GPT:
    def __init__(self, model):
        self.model = model
        self.tokenizer = tiktoken.encoding_for_model(self.model)
        self.model_candidate_tokens = {
            "gpt-3.5-turbo": {
                "gpt-3.5-turbo": 4096,
                "gpt-3.5-turbo-16k": 16384,
            },
            "gpt-4": {
                "gpt-4": 8192,
                "gpt-4-32k": 32768,
            },
            "gpt-4o-mini": {
                "gpt-4o-mini": 128000,
            },
            "gpt-5-nano": {
                "gpt-5-nano": 400000,
            },
        }
        return

    def get_specific_tokens_model(self, text_in, out_tokens):
        in_tokens = len(self.tokenizer.encode(text_in))
        tokens = in_tokens + out_tokens
        for candidate, max_tokens in self.model_candidate_tokens.get(self.model, {}).items():
            if max_tokens >= tokens:
                break
        else:
            candidate = ""
        return in_tokens, candidate

    def run_gpt(self, text_in, out_tokens):
        in_tokens, specific_tokens_model = self.get_specific_tokens_model(text_in, out_tokens)
        if not specific_tokens_model:
            return ""

        logger.info("I'm alive! Please wait awhile >< ...")

        extra_args = {}
        if specific_tokens_model.startswith("gpt-5"):
            extra_args["reasoning_effort"] = "minimal"

        completion = openai.ChatCompletion.create(
            model=specific_tokens_model,
            n=1,
            max_completion_tokens=out_tokens,
            messages=[
                {"role": "user", "content": text_in},
            ],
            **extra_args,
        )

        choice = completion.choices[0]
        if getattr(choice, "finish_reason", None) == "length":
            logger.warning(f"Output truncated due to max_completion_tokens={out_tokens}")

        text_out = choice.message.content or ""
        return text_out.strip()


class State:
    def __init__(self, save_file=""):
        self.save_file = save_file
        self.log = ""
        self.loop_count = 6
        self.wrong_count = 0
        self.custom_notes = []
        self.ended = False
        return

    def save(self):
        if not self.save_file:
            return
        data = {
            "log": self.log,
            "loop_count": self.loop_count,
            "wrong_count": self.wrong_count,
            "custom_notes": self.custom_notes,
            "ended": self.ended,
        }
        write_json(self.save_file, data, indent=2)
        return

    def load(self):
        data = read_json(self.save_file)
        self.log = data.get("log", "")
        self.loop_count = data.get("loop_count", 6)
        self.wrong_count = data.get("wrong_count", 0)
        self.custom_notes = data.get("custom_notes", [])
        self.ended = data.get("ended", False)
        return


class Game:
    def __init__(self, config):
        self.state_dir = config.state_dir
        self.output_dir = config.output_dir
        self.gpt = GPT(config.model)
        self.review_gpt = GPT(config.review_model)
        self.max_saves = 4
        self.state = State()
        self.report_file = ""
        return

    def append_log(self, text):
        text = text.strip()
        if text:
            self.state.log += f"\n{text}"

    def show_and_log(self, lines, length_threshold=35):
        pause_cues = (
            "突然",
            "接著",
            "但是",
            "然而",
            "不過",
            "發現",
            "意識到",
            "音樂盒",
            "詛咒",
            "女巫",
            "賽樂",
            "威廉斯",
        )
        for line in lines:
            if not line:
                continue
            for para in str(line).split("\n"):
                para = para.strip()
                if not para:
                    continue
                self.append_log(para)
                print(f"\n{para}")
                if len(para) >= length_threshold or any(cue in para for cue in pause_cues):
                    input()

    def ask_choice(self, prompt_text, valid_choices, allow_custom_other=False, custom_label="其他", custom_choice="4"):
        while True:
            ans = input(f"\n{prompt_text}\n請輸入選項： ").strip()
            if ans in valid_choices:
                if allow_custom_other and ans == custom_choice:
                    custom = input(f"\n請輸入你的「{custom_label}」想法： ").strip()
                    if custom:
                        self.state.custom_notes.append(f"{custom_label}：{custom}")
                        self.append_log(f"你的想法（{custom_label}）：{custom}")
                    else:
                        self.append_log(f"你選擇了{custom_label}。")
                    return ans
                return ans
            print("無效的輸入，請重新輸入選項數字。")

    def ask_open_answer(self, question_text, reference_answer, max_wrong_before_hint=2, hint_text="", max_wrong_before_reveal=3, reveal_text="", wrong_msg="", hint_on_wrong=False):
        wrong_tries = 0
        while True:
            user_ans = input(f"\n{question_text}\n你的回答： ").strip()
            self.append_log(f"問題：{question_text}｜你的回答：{user_ans}")

            if not user_ans:
                is_ok = False
            else:
                gpt_in = (
                    f"題目：{question_text}\n"
                    f"標準參考答案：{reference_answer}\n"
                    f"玩家回答：{user_ans}\n\n"
                    f"請嚴格判斷玩家回答是否正確回答了題目：\n"
                    f"1. 只有當玩家回答的內容真正符合「標準參考答案」的核心意思或相似說法時，才輸出 {{\"correct\": true}}。\n"
                    f"2. 如果玩家回答「不知道」「不清楚」「啊?」等敷衍/沒作答內容，或是在反問、吐槽、答非所問，一律輸出 {{\"correct\": false}}。\n"
                    f"只輸出 JSON，不要其他文字。"
                )
                gpt_out = self.gpt.run_gpt(gpt_in, 400)
                is_ok = parse_json_bool(gpt_out, "correct") is True

            if is_ok:
                self.append_log("回答正確。")
                return user_ans

            wrong_tries += 1
            self.state.wrong_count += 1
            if wrong_msg:
                print(f"\n{wrong_msg}")
                self.append_log(wrong_msg)

            if reveal_text and wrong_tries >= max_wrong_before_reveal:
                print(f"\n{reveal_text}")
                self.append_log(reveal_text)
                return user_ans

            if hint_text and (wrong_tries >= max_wrong_before_hint or hint_on_wrong):
                print(f"\n{hint_text}")
                self.append_log(hint_text)

    def gen_bystander_loop_scene(self):
        gpt_in = (
            f"請寫一段簡短的劇情（約3到5句話，繁體中文，語氣平實自然，不要華麗或抒情描寫）。\n"
            f"人稱與角色：用第二人稱「你」稱呼玩家；漢克是丈夫，蒂娜是漢克的妻子，人物關係不要搞錯。\n"
            f"請遵守以下規則：\n"
            f"1. 自行構想一個合理且每次不同的意外死因，描寫蒂娜遭遇意外而身亡或失去呼吸，這種意外是外力造成的，比如被車撞，被招牌砸，而不是蒂娜突然自己死了，而你(玩家扮演的角色)旁觀這一切（不要每次都用同一種死法，也不要超展開或亂加奇怪設定。另外，主角只是旁觀，沒有介入，不要寫什麼上前觀察蒂娜，和蒂娜一起走之類的劇情）。\n"
            f"2. 音樂盒是漢克原本就拿在身上的，只稱呼「音樂盒」，不要加任何形容詞或描述，也不要讓音樂盒從奇怪的地方冒出來。\n"
            f"3. 結尾直接寫漢克轉動音樂盒(注意，是漢克轉的)、倒轉時間，一陣失重感後，你回到最初那條熱鬧的街道即可。禁止寫「握緊丈夫的手」「風聲留在耳畔」等錯誤關係或浮誇抒情句。\n"
            f"只輸出劇情本身，不要標題或額外說明。"
        )
        scene = self.gpt.run_gpt(gpt_in, 1200).strip()
        if not scene:
            scene = self.gpt.run_gpt(gpt_in, 1200).strip()
        return scene

    def gen_leave_villa_loop_scene(self):
        gpt_in = (
            f"請寫一段簡短的劇情（約3到5句話，繁體中文，語氣平實自然，不要華麗或抒情描寫）。\n"
            f"人稱與角色：用第二人稱「你」稱呼玩家；漢克是丈夫，蒂娜是漢克的妻子，人物關係不要搞錯。\n"
            f"請遵守以下規則：\n"
            f"1. 自行構想一個合理且每次不同的意外死因，描寫蒂娜遭遇意外而身亡或失去呼吸，這種意外是外力造成的，比如被車撞，被招牌砸，而不是蒂娜突然自己死了，而你(玩家扮演的角色)旁觀這一切（不要每次都用同一種死法，也不要超展開或亂加奇怪設定。）。\n"
            f"2. 音樂盒是漢克原本就拿在身上的，並且一直是他拿的，只稱呼「音樂盒」，不要加任何形容詞或描述，也不要讓音樂盒從奇怪的地方冒出來。\n"
            f"3. 結尾直接寫漢克轉動音樂盒(注意，是漢克轉的)、倒轉時間，一陣失重感後，你回到最初那條熱鬧的街道即可。禁止寫浮誇抒情句。\n"
            f"只輸出劇情本身，不要標題或額外說明。"
        )
        scene = self.gpt.run_gpt(gpt_in, 1200).strip()
        if not scene:
            scene = self.gpt.run_gpt(gpt_in, 1200).strip()
        return scene

    def generate_final_report(self):
        notes_block = ""
        if self.state.custom_notes:
            notes_block = "\n玩家自填想法：\n" + "\n".join(self.state.custom_notes)

        raw_log = self.state.log[-8000:]
        draft_prompt = (
            f"以下是一場文字冒險遊戲的遊玩紀錄：\n{raw_log}\n{notes_block}\n\n"
            f"請根據上述遊玩紀錄，撰寫一份具體、平實且有條理的「遊戲報告摘要」（繁體中文，約180到300字）。\n"
            f"要求如下：\n"
            f"1. 必須點出這場遊玩中的實際細節：例如玩家在選項或問答中的選擇／回答、自填想法（若有）、推理出死亡規律與詛咒真相的過程，以及最後如何解決賽樂與威廉斯先生。\n"
            f"2. 嚴格以紀錄內容為準，不得捏造紀錄中沒有的人物、線索或設定，也不得寫反蒂娜與漢克的死亡規律。\n"
            f"3. 語氣自然清楚、像真的在回顧這場遊玩，不要用「跌宕起伏」「張力十足」「自我救贖」「正義之舉」這類空泛浮誇的文宣腔。"
        )
        draft_summary = self.review_gpt.run_gpt(draft_prompt, 1500)
        if not draft_summary:
            draft_summary = "你在時間迴圈中逐步推理出死亡規律與詛咒真相，並在最後阻止了賽樂與威廉斯先生，成功救下漢克與蒂娜。"

        digest_prompt = (
            f"原始遊玩紀錄：\n{raw_log[-4000:]}\n{notes_block}\n\n"
            f"剛剛生成的遊戲報告草稿：\n{draft_summary}\n\n"
            f"請核對草稿與原始紀錄：\n"
            f"1. 刪除任何誇大空洞的形容詞，保留具體的遊玩選擇、推理過程與玩家自填想法。\n"
            f"2. 修正任何與紀錄不符或語意不通順的地方。\n"
            f"3. 輸出最終報告正文（繁體中文，約400到500字，只輸出報告內容，不要加標題或前綴）。"
        )
        refined_summary = self.review_gpt.run_gpt(digest_prompt, 1500)
        final_summary = refined_summary if refined_summary else draft_summary

        full_report = (
            f"=== 遊戲報告 ===\n"
            f"{final_summary}\n\n"
            f"你總共輪迴了 {self.state.loop_count} 次，選擇錯誤 {self.state.wrong_count} 次。"
        )
        return full_report

    def run_start(self):
        while True:
            start_in = input("\n(1) 開始新遊戲\n(2) 讀取舊存檔\n請選擇： ").strip()
            if start_in in ("1", "2"):
                break

        save_list_text = "\n存檔列表：\n"
        saveid_to_exist = {}
        for i in range(self.max_saves):
            sid = str(i + 1)
            sfile = os.path.join(self.state_dir, f"save_{sid}.json")
            exists = os.path.exists(sfile)
            saveid_to_exist[sid] = exists
            save_list_text += f"({sid}) {'舊有存檔' if exists else '空白存檔'}\n"

        while True:
            use_sid = input(f"{save_list_text}\n使用存檔欄位： ").strip()
            if start_in == "1" and use_sid in saveid_to_exist:
                break
            if start_in == "2" and saveid_to_exist.get(use_sid, False):
                break

        use_save_file = os.path.join(self.state_dir, f"save_{use_sid}.json")
        self.report_file = os.path.join(self.output_dir, f"report_{use_sid}.txt")
        self.state = State(use_save_file)

        if start_in == "2":
            self.state.load()
            if self.state.ended:
                print("\n此存檔已完成通關，將為你展示先前報告或重新開始。")

        self.play_story()
        return

    def play_story(self):
        # 開場與第一次輪迴
        self.show_and_log([
            "你穿越了！不要管為什麼穿越，總之，你現在在一個遊戲之中，系統告訴你，你現在叫蘇珊，要完成任務才能回到原本的世界。",
            "你現在一條熱鬧的街道上，行人來來往往，一個名為漢克的男人從你面前走過，他是任務目標，你的任務是幫他拯救他的妻子。",
            "漢克走進一條小巷時，突然被一個人拉住，這個人有一雙藍色的眼睛，身上有一股若有似無的幽香，他說了一句莫名其妙的話:「你改變不了結局，所以，不要做無謂的嘗試。」",
        ])

        choice_1 = self.ask_choice(
            "你覺得這個人：\n1. 有精神病\n2. 是個會魔法的巫師\n3. 正在製作整蠱影片\n4. 其他",
            {"1", "2", "3", "4"},
            allow_custom_other=True,
            custom_label="藍眼人的身分",
        )
        self.append_log(f"藍眼人想法選擇：{choice_1}")
        self.state.save()

        self.show_and_log([
            "漢克覺得這個人莫名其妙，他沒當一回事，去和自己的妻子會合，她叫蒂娜。",
            "從他們口中，你得知蒂娜找到了他們家的傳家寶，現在要去取。一路跟隨他們來到一棟別墅，這棟別墅的位置有些偏僻，沒什麼行人，也沒什麼車，別墅屬於一位名叫威廉斯先生的人，他的管家將東西拿給蒂娜，那是一個音樂盒。",
            "你覺得這個音樂盒很好看，很符合你的喜好。",
            "接著，蒂娜表示她知道漢克今天要去買新上架的小說，她正好有事，所以她打算順路去買，請漢克幫忙把音樂盒帶回家。",
            "你目送蒂娜腳步輕快地離開，接著，碰！",
            "蒂娜的身體被撞飛，像布偶般高高拋起，最後重重摔在地上。骨頭斷裂的聲音清晰可聞，鮮血迅速湧出，染紅地面。",
            "漢克急急忙忙的跑過去，但蒂娜已經沒了呼吸，他悲慟不已。",
            "突然，你看到漢克的眼神變的迷茫，像是被蠱惑似的拿出音樂盒開始轉動。",
            "音樂聲響起，音樂盒突然綻放耀眼的光芒，你不由得閉上眼睛，感覺自己在往下墜落。",
            "當你再度睜開眼睛時，你回到了你剛穿進遊戲裡時所在的街道，漢克再次從你面前經過，只不過，這次他的樣子十分匆忙，咻的一下就不見人影了。",
            "你似乎意識到了什麼。",
        ])

        self.ask_open_answer(
            question_text="音樂盒有什麼作用？",
            reference_answer="倒流時間（回到過去／時間倒轉／讓時間重來）",
            max_wrong_before_hint=2,
            hint_text="提示：音樂盒讓你回到了事件發生前，所以？",
            max_wrong_before_reveal=3,
            reveal_text="答案：倒流時間",
        )

        self.ask_open_answer(
            question_text="有個人和你一起回來了，那個人是？",
            reference_answer="漢克",
            wrong_msg="拜託，人名就那兩個，蒂娜和漢克，這都能錯？",
        )
        self.state.save()

        # 第二次輪迴與旁觀/介入選擇
        self.show_and_log([
            "你迅速跟上漢克，接著在巷子中又遇到那個有藍色眼睛的男人。",
            "「你改變不了結局，所以，不要做無謂的嘗試。」他說了和上次一樣的話。",
            "漢克質問他是否知道些什麼，但男人直接離開了。",
            "漢克當然不相信男人的話，他覺得只要避開那條馬路就好。",
            "他重複之前的流程，和蒂娜會合，聽她講述傳家寶的事情，接著一起來到威廉斯先生的別墅拿音樂盒。",
            "漢克帶著蒂娜來到另一條馬路，既然那條馬路會出意外，那避開就好了。",
            "綠燈亮起，漢克確認所有車輛都停下後，和蒂娜一起過馬路。",
            "但你注意到有一輛原本已經停下的車子似乎是煞車失靈，突然加速往前衝。",
            "「小心！」你忍不住大喊。",
            "危急時刻，蒂娜一把推開漢克，但自己來不及閃躲，被車撞飛，在死去前，她說了一句話:「不要感到愧疚。」",
            "你看到漢克站在那裡，久久沒有動作，接著，他拿出那個音樂盒，希望他還能再一次回到過去。",
            "他成功了，你和他一起回到了那條熟悉的街道。",
        ])

        bystander_count = 0
        while True:
            act = self.ask_choice(
                "經過兩次輪迴，你決定這次：\n1. 繼續旁觀\n2. 嘗試介入",
                {"1", "2"},
            )
            if act == "2":
                break

            bystander_count += 1
            self.state.loop_count += 1
            if bystander_count >= 3:
                self.show_and_log([
                    "不要再旁觀了！你當這是看電影嗎？快想辦法幫他們！",
                ])
                self.state.save()
                break

            scene = self.gen_bystander_loop_scene()
            self.show_and_log([scene])
            self.state.save()

        # 介入與別墅/離開選擇
        self.show_and_log([
            "你決定不再旁觀，而是和漢克一起嘗試阻止蒂娜的死亡。",
            "那個藍色眼睛的男人再度出現，說了一模一樣的話，而漢克這次死死的抓住他，不讓他離開。",
            "「你改變不了結局。」男人只是重複這句話，接著，他看到了你。",
            "「你去找她，她知道怎麼辦。」他指著你說。",
            "漢克轉頭看向你，他覺得你有點眼熟，似乎在前兩次，有這麼一個人一直在他附近晃悠。",
            "漢克手上的力道鬆了，男人趁此機會一溜煙跑走了。",
            "你無語的看著離開的男人。",
            "漢克像是抓住救命稻草一樣，問:「你知道怎麼救蒂娜？」",
            "你回答:「不知道，但當你轉動音樂盒時，我也會回到過去，所以我會幫你。」",
            "你們一起找到蒂娜，蒂娜對你的出現感到奇怪，你說你是：",
        ])

        identity_choice = self.ask_choice(
            "1. 漢克的遠房親戚\n2. 芭芭拉小魔仙\n3. 想直接跳過期末的學生\n4. 其他",
            {"1", "2", "3", "4"},
            allow_custom_other=True,
            custom_label="對蒂娜說的身分",
        )
        self.append_log(f"對蒂娜說的身分選擇：{identity_choice}")

        self.show_and_log([
            "蒂娜對你的回答感到疑惑，但在漢克的再三擔保下，她答應讓你一起行動。",
            "敏銳的蒂娜發現漢克的臉色不太好，詢問他的情況。",
            "「最近我好像被邪靈附身了，一直在做惡夢，哈哈，開玩笑的，這世上怎麼會有邪靈。」漢克說。",
            "「誰知道呢？」蒂娜說。",
            "你們一起來到威廉斯先生的別墅，他的管家把音樂盒拿給蒂娜。",
        ])

        while True:
            villa_choice = self.ask_choice(
                "這時，你決定：\n1. 進入別墅\n2. 直接離開",
                {"1", "2"},
            )
            if villa_choice == "1":
                break
            self.state.loop_count += 1
            leave_scene = self.gen_leave_villa_loop_scene()
            self.show_and_log([leave_scene])
            self.state.save()

        self.show_and_log([
            "你覺得在室內也許會比較安全，於是上前一步，向管家提出想進入別墅，向威廉斯先生致謝。管家向威廉斯先生徵得同意後，讓你們進來。",
            "別墅內部的空間很寬敞，挑高的天花板上掛著一盞華麗的水晶燈，管家讓他們在沙發坐下，接著去準備紅茶。",
            "蒂娜拍拍漢克的肩膀，表示想和他換位置。",
            "她坐到你的身邊:「很高興認識你，蘇珊。」",
            "「我也很高興認識你。」",
            "當你們要進一步說話時，威廉斯先生從樓梯上走下來。",
            "「抱歉。」他說。",
            "「您不用道歉。」蒂娜不知道為何威廉斯先生要道歉，她站起來「該道歉的是我們，打擾了」",
            "威廉斯先生搖搖頭:「不，我確實該道歉。」",
            "天花板上的水晶吊燈突然劇烈搖晃，接著墜落，而蒂娜正好在水晶吊燈下方。",
            "碰！水晶燈砸到地板上，發出清脆的撞擊聲，接著，鮮血慢慢地從水晶燈碎片下流出。「很抱歉，我無法救下你，女士。」威廉斯先生哀傷地注視著被水晶燈砸中的蒂娜。",
            "漢克立刻問他:「你知道些什麼，對嗎？」",
            "威廉斯先生朝你這裡看來:「這是詛咒。」",
            "接著，他的視線落在那個音樂盒上，似乎在暗示什麼「對你們兩人的詛咒。」",
            "當漢克還要繼續發問時，威廉斯先生打斷了他:「你快失去拯救她的時機了。」",
            "漢克一愣，接著立刻明白威廉斯先生的意思，他立刻轉動音樂盒。",
            "你又回到了那條街上。",
        ])
        self.state.save()

        # 死亡規律推理
        rule_q = "經過這幾次輪迴，細心的你發現蒂娜的死亡有個規律，這個規律是："
        rule_ref = "原本會死的人是漢克，但蒂娜每次都替漢克死亡"
        self.ask_open_answer(
            question_text=rule_q,
            reference_answer=rule_ref,
            max_wrong_before_hint=1,
            hint_text=(
                "你沒有想明白蒂娜幾次死亡的共通點，你與漢克沒能阻止蒂娜再度死亡，你們再度開啟新的輪迴。\n"
                "這次，你終於想到了其中規律。（提示：第一次，蒂娜走了原本應該是漢克要去走的馬路，第二次，她把漢克推開，上一次，她與漢克交換了位置。）"
            ),
            max_wrong_before_reveal=2,
            reveal_text=(
                "你不斷輪迴，最終，那個音樂盒再也無法發出聲音，無法再倒流時間，接著，你死了。\n"
                "哈哈，開玩笑的，我們是個善良的遊戲，樂於給玩家試錯的機會。\n"
                f"這次，你終於想到了規律。原來，在每次輪迴之中，{rule_ref}！\n"
                "天啊，你居然現在才找到這個規律！"
            ),
        )
        self.show_and_log([
            "你解開了部分謎題，但真相依舊樸朔迷離。",
        ])
        self.state.save()

        # 尋找藍眼人與花店
        self.show_and_log([
            "有個每次在輪迴開頭都會出現的人，他似乎知道些什麼，你決定去找他。",
        ])
        self.ask_open_answer(
            question_text="這個人是？",
            reference_answer="藍眼男人，或者每次都會出現並說你無法改變結局的男人",
            max_wrong_before_reveal=3,
            reveal_text="答案：那個有藍色眼睛的男人",
        )

        self.show_and_log([
            "你來到小巷，漢克已經離開了，那個男人也不見蹤影，你順著之前男人離開的方向走過去，這裡有幾家店，他可能在哪裡？",
            "（提示：你第一次遇見他時，發現了什麼）",
        ])
        while True:
            shop_choice = self.ask_choice(
                "1. 花店\n2. 便當店\n3. 五金行",
                {"1", "2", "3"},
            )
            if shop_choice == "1":
                break
            self.state.wrong_count += 1
            print("\n好像不是這裡，再想想他身上的線索吧！")

        self.show_and_log([
            "你在花店找到了這位藍眼男子，你叫住他，並得知他的名字是賽樂。",
            "你出示音樂盒的照片，詢問他知道些什麼。",
            "「這是個被詛咒的音樂盒。」他說。",
            "「詛咒是指，一定有一個人要死？」你追問。",
            "「是的，所有擁有這個音樂盒的家族都會遭遇不幸。」他說。",
            "「所以，這是個無限輪迴，是由誰先開始的呢？」你繼續問。",
            "賽樂愣住，露出驚訝的表情:「你居然這麼快就猜到了？那我就把我所知道的全部告訴你吧，據說，這是個邪惡的女巫所製作的音樂盒，難以被破壞，這位女巫以負面情緒滋養自身，目前下落不明。」",
            "「要找到女巫？並毀掉音樂盒？」你問。",
            "「我只能幫到這裡了，剩下的你要自己想辦法。」",
            "他給了你一根像樹枝的東西:「也許這個能幫到你。」",
            "你來到威廉斯先生的別墅前時，漢克與蒂娜正要進去，你也跟著進去。",
            "你在玄關處叫住漢克，並把你的發現告訴他。",
            "「只要我死了，蒂娜就可以活下來，是嗎？」漢克說，他下定了決心。",
            "漢克走到沙發中間坐下，蒂娜對你這個突然多出來的陌生人感到奇怪，想跟漢克換個位置，坐到你旁邊。",
            "但她還沒開口，漢克就先說話了:「威廉斯先生來了。」",
            "他往前走了幾步。",
            "「你們好。」威廉斯先生點點頭，從樓梯走下。",
            "蒂娜與你回頭去看他，接著就聽到天花板傳來異動。",
            "水晶吊燈往下掉落，並且，吊燈不是直直落下的，而是朝著漢克的方向掉落，就像是長了眼睛。",
            "「漢克！」在蒂娜的驚呼聲中，漢克狠狠的被吊燈砸中頭部，倒在地上。",
            "「無法避免......嗎？」你發現吊燈實際掉落的位置與本應掉落的位置有明顯的偏差。",
            "「漢克！你醒醒！」蒂娜爆發出驚人的力量，硬是把吊燈給推開。",
            "但漢克沒有反應，眼睛緊閉。",
            "你有話想問威廉斯先生，他似乎也是知情人之一。",
            "「我知道你想問什麼，但我也沒有方法，這是個被詛咒的音樂盒，除非它消失。」威廉斯先生遺憾的搖搖頭。",
            "「所以，能毀了它嗎？」你問。",
            "「女巫的造物，不是個能輕易毀壞的東西。」威廉斯先生說。",
            "蒂娜沒去聽你們的談話，她突然覺得，那個音樂盒在召喚她，她慢慢走向音樂盒，小心翼翼的拿起它，開始轉動。",
            "你又回到了那條街道，這是第幾次來著？",
            "此時，任務也產生了變動。",
            "請幫助蒂娜拯救她的丈夫。",
            "如同你的猜測，漢克與蒂娜都想拯救對方，最後陷入了無限循環。",
            "而現在，你有另一個猜測想驗證。",
            "你直接來到威廉斯先生的別墅，在管家打開門後直接進去，拿起放在一樓的音樂盒轉身就走。",
            "接著，你去找賽樂。",
            "他對於你把音樂盒拿走這件事相當驚訝。",
        ])

        while True:
            take_choice = self.ask_choice(
                "你之所以拿走音樂盒，是為了：\n1. 因為好玩\n2. 想要私藏這個音樂盒\n3. 想確認詛咒的源頭是否真的是音樂盒",
                {"1", "2", "3"},
            )
            if take_choice == "3":
                break
            self.state.wrong_count += 1
            print("\n這不是你真正的目的，再選一次吧！")

        self.show_and_log([
            "「沒錯，我把音樂盒帶出來了，你不是說不管怎麼做都無法改變結局嗎？那我讓這個被詛咒的音樂盒遠離他們，是不是就能改變他們的命運？」你說。",
            "「......也許吧，但這個音樂盒依舊存在。」賽樂說。",
            "「他們就無法逃脫死亡？」你說。",
            "「我不知道，我和你說了，我所知甚少。」",
            "你看著他:「你給我武器，是用來毀掉音樂盒的？」",
            "你所說的武器，是指那根很像樹枝的東西，現在它變成了一把手槍。",
            "「為什麼不由你自己毀掉呢？」你問。",
            "「我無法損毀音樂盒，也許換個人來就可以，我看的出來，你不是一般人。」賽樂說。",
            "「原來是這樣的設定嗎？」",
            "你離開花店，還沒走到威廉斯先生的別墅，就看到前面圍了一群人。",
            "你擠過人群，看到漢克渾身是血的倒在地上，旁邊是一塊染血的招牌。",
            "「怎麼又一次......明明應該是我......」蒂娜失魂落魄。",
            "「......明明沒碰到音樂盒，也會受到詛咒嗎？」你看著手中的音樂盒。",
            "音樂盒能讓人重生，重生並不像是詛咒。而音樂盒受到詛咒的事情是賽樂與威廉斯先生說的，他們說的就一定是對的嗎？",
        ])

        while True:
            curse_choice = self.ask_choice(
                "你思考後，覺得詛咒與音樂盒：\n1. 無關\n2. 有關",
                {"1", "2"},
            )
            if curse_choice == "1":
                break
            self.state.wrong_count += 1
            print("\n再仔細想想音樂盒的能力與兩人的說法。")

        self.show_and_log([
            "你意識到詛咒與音樂盒無關後，有些文字浮現，喔，天啊，居然是音樂盒的物品說明！",
            "被詛咒的？音樂盒:一個可以倒流時間的音樂盒，女巫為了幫助人們挽回遺憾，製作了這個音樂盒，這位女巫雖然以負面情緒滋養自身，但是個善良的女巫。",
            "你看完這段文字後，蒂娜拿走了音樂盒。",
            "她要倒流時間，救下漢克。",
            "你又又又回到了那條街道。",
            "現在你能確認，音樂盒與所謂的詛咒無關。",
        ])

        reason_choice = self.ask_choice(
            "你為什麼會這麼推測呢？\n1. 我不知道啊，答案自己就冒出來了\n2. 哈哈哈哈，因為我是天才！\n3. 因為……(自行輸入)\n4. 音樂盒能倒流時間，讓一切重來，這與表面上詛咒的內容:讓情侶其中一人死亡的目的不符。也可以說這個音樂盒是為了能讓情侶陷入無限循環，藉此收集負面情緒，但如果只是要收集負面情緒，這似乎沒有必要。女巫都能製造出倒流時間的音樂盒了，製造大動亂讓無數人恐慌豈不是更有效率的做法?再者，若詛咒是音樂盒帶來的，那麼蒂娜與漢克剛拿到音樂盒就遭到詛咒，那為何威廉斯先生仍舊好好的，一點事都沒有?",
            {"1", "2", "3", "4"},
            allow_custom_other=True,
            custom_label="推測理由",
            custom_choice="3",
        )
        self.append_log(f"推測理由選擇：{reason_choice}")

        while True:
            culprit_choice = self.ask_choice(
                "那問題來了，詛咒是誰下的？\n1. 威廉斯先生\n2. 管家\n3. 賽樂\n4. 作者無形的大手",
                {"1", "2", "3", "4"},
            )
            if culprit_choice == "3":
                break
            self.state.wrong_count += 1
            print("\n再想想看，誰是最早出現並主動接觸他們的人？")

        self.show_and_log([
            "沒錯，賽樂每次都會最先出現，他最可能藉著相遇的時候給漢克或蒂娜下詛咒。",
            "你拿出手槍，隨著你解開一個個謎團，手槍也出現了物品說明。",
            "女巫的魔杖:女巫經常使用的魔杖，這位女巫不喜歡魔杖原本的樣子，因此賦予魔杖能改變外表的作用，如今，這根魔杖變成了手槍，這就是時代的改變嗎？",
            "你看著手槍，你之前試過，這是貨真價實的手槍，真的可以開槍。",
            "這東西可比魔法好用多了。",
            "你趕在賽樂與蒂娜相遇前，把蒂娜拉走，並告訴她自己有辦法拯救她的丈夫。",
            "她在之前的輪迴中見過你，因此選擇相信你。",
            "現在，你想起自己的身分，也能直接召換音樂盒。",
            "你把音樂盒給蒂娜，讓她遇到危險就啟動音樂盒。",
            "接著你和蒂娜一起去找漢克，一無所知的他朝著蒂娜招手。",
            "雙方剛會合，你們就聽到了一陣急促的腳步聲，",
            "你朝聲音的方向看去，發現是賽樂！他正急速朝這裡跑過來。",
            "你讓蒂娜立刻帶著漢克離開，自己嘗試阻止賽樂。",
            "他一定是想要給蒂娜和漢克下詛咒！",
            "「看來你已經想起來了。」賽樂說。",
            "沒錯，你已經知道了你在這個遊戲中扮演什麼身分，你是：",
        ])

        self.ask_open_answer(
            question_text="你在這個遊戲中扮演什麼身分？",
            reference_answer="女巫",
            max_wrong_before_reveal=3,
            reveal_text="答案：女巫",
        )

        self.show_and_log([
            "「是啊，我想起來了，並且你們一直想讓我毀了音樂盒。」你說。",
            "賽樂與威廉斯先生都說這個音樂盒受到詛咒，話裡話外都在暗示:想解決問題就只能毀了音樂盒。",
            "但你對此一直抱有疑惑，直到看到音樂盒的說明後，你確認這兩人不是好人。",
            "此時，屬於女巫的記憶也湧入你的腦海中。",
            "女巫、賽樂與威廉斯先生都會魔法，他們曾經是好友。三人都能藉由吸收負面情緒增強力量。善良的女巫通常會主動尋找情緒低落的人，暗中吸收他們的負面情緒。在見識過許多不幸後，她希望能挽回人們的遺憾，於是憑藉自己的聰明才智，耗費大量心血製作出能夠倒流時間的音樂盒。然而，她不知道賽樂與威廉斯先生和自己不同，他們會主動製造災難，以獲取更多負面情緒。災難發生後，人們多次使用音樂盒挽回遺憾，讓兩人的計畫付諸流水。於是，他們決定殺死女巫並摧毀音樂盒。但女巫將太多力量耗費在音樂盒上，被重傷後失去記憶。她在完全失去記憶前躲了起來，並將音樂盒設定為只有不會魔法的人才能使用。賽樂和威廉斯先生找不到女巫，又無法直接摧毀音樂盒，兩人便想出一個辦法：選定一對愛人，詛咒其中一人，再將音樂盒交給他們，讓兩人如同蒂娜與漢克一樣陷入無限循環，藉此迅速耗盡音樂盒的魔力。每次啟動循環都會消耗少量生命力，次數越多，消耗也越大，直到情侶的生命力燃燒殆盡，再也無法使用音樂盒。然而，他們沒想到女巫有一天竟會以失去記憶的模樣重新出現。兩人原本打算直接殺了她，但轉念一想，或許能利用失去記憶的女巫，誘使她親手摧毀音樂盒。等音樂盒毀了，再殺死女巫也不遲。",
            "天啊，真是太邪惡了！讀完記憶後，你這麼想著。",
        ])

        while True:
            plot_choice = self.ask_choice(
                "你決定：\n1. 阻止賽樂與威廉斯先生的邪惡陰謀\n2. 嘻嘻嘻嘻我要毀滅世界",
                {"1", "2"},
            )
            if plot_choice == "1":
                break
            self.state.loop_count += 1
            self.show_and_log([
                "你決定與賽樂和威廉斯先生重修舊好，一起毀滅世界，碰的一聲，世界和你們一起被炸成了煙火。",
                "好了世界毀滅了，你滿意了嗎？雖然我覺得這個結局也不錯，但給我重選！",
            ])
            self.state.save()
            self.ask_choice(
                "你決定：\n1. 阻止賽樂與威廉斯先生的邪惡陰謀\n2. 阻止賽樂與威廉斯先生的邪惡陰謀",
                {"1", "2"},
            )
            print("\n你沒有選擇，給我乖乖的拯救世界吧！")
            break

        self.show_and_log([
            "賽樂拿出魔杖開始念咒語，他是巫師，既然這個副本都有女巫了，那有巫師也很正常。",
            "但他的咒語太長了，你直接一槍崩了他。",
            "手槍果然比較好用！",
            "殺死賽樂後，你找到蒂娜和漢克，他們都還沒有死，威廉斯先生也還沒出現。",
            "「你沒事吧。」蒂娜擔憂的問。",
            "你搖搖頭，並說自己已經解決了那個男人，但是還有一個人需要解決。",
            "手機鈴聲響起，是威廉斯先生打給你。",
            "「想必你已經恢復記憶了，那就來我的別墅吧，我們最後做個了結。」威廉斯先生說，電話中傳來隱隱約約的交談聲與車子呼嘯而過的聲音。",
            "「就我們兩個嗎？好啊，你等著。」你說。",
        ])

        while True:
            final_act = self.ask_choice(
                "接下來，你要如何行動？\n1. 前往別墅與威廉斯先生決一死戰\n2. 躲起來，暗中守護蒂娜與漢克。",
                {"1", "2"},
            )
            if final_act == "2":
                break
            self.state.loop_count += 1
            self.show_and_log([
                "你來到威廉斯先生的別墅，但那裡空無一人，你意識到自己上當了，威廉斯先生他沒有在別墅等你，而是去對漢克和蒂娜下手。",
                "但這是個善良的遊戲，雖然現在你沒有音樂盒，但依然可以倒流時間。",
                "手機鈴聲響起，是威廉斯先生打給你。",
                "「想必你已經恢復記憶了，那就來我的別墅吧，我們最後做個了結。」威廉斯先生說，電話中傳來隱隱約約的交談聲與車子呼嘯而過的聲音。",
                "「就我們兩個嗎？好啊，你等著。」你說。",
            ])
            self.state.save()
            self.ask_choice(
                "接下來，你要如何行動？\n1. 前往別墅與威廉斯先生決一死戰（不可選）\n2. 躲起來，暗中守護蒂娜與漢克",
                {"2"},
            )
            break

        self.show_and_log([
            "你覺得其中有詐，威廉斯先生的別墅位置偏僻，若他在別墅，怎麼會有這麼明顯的交談聲與車流聲？",
            "他在騙人。",
            "你假裝離開，實則躲在一旁。",
            "果然，不久後，威廉斯先生出現在漢克與蒂娜面前。",
            "他要殺了這對情侶中的一人，這樣另一個人就會轉動音樂盒，倒流時間，讓一切恢復原狀，他也能重新籌謀。",
            "但很可惜，他的打算落空了，在威廉斯先生動手前，你先行開槍，殺死了他。",
            "恭喜你，成功拯救蒂娜與漢克，通關遊戲！",
        ])

        report_text = self.generate_final_report()
        self.state.ended = True
        self.append_log(report_text)
        self.state.save()
        if self.report_file:
            write_txt(self.report_file, report_text)

        print(f"\n{report_text}\n")
        return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", type=str, default="lab2_2_config.json")
    arg = parser.parse_args()

    openai.api_key = input("OpenAI API Key: ").strip()
    config = Config(arg.config_file)
    game = Game(config)
    game.run_start()
    return


if __name__ == "__main__":
    main()
    sys.exit()