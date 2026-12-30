"""Offline tests: no model is called. Run with `python -m pytest -q`."""

import json
from fractions import Fraction

from kalari_tutor import config, tutor
from kalari_tutor.llm import Client, parse_json
from kalari_tutor.mathcheck import arithmetic, check_steps, malayalam_share, numbers, states

import pytest

ITEMS = tutor.load_problems()


@pytest.fixture(autouse=True)
def fake_models(monkeypatch):
    for name in ("TUTOR_MODEL", "STUDENT_MODEL", "JUDGE_MODEL"):
        monkeypatch.setattr(config, name, "fake-model")


# ------------------------------------------------------------------------------------------ the checks in code

def test_numbers_and_states():
    assert numbers("കൃത്യത 85% ആണ്, 10,000 tokens") == [Fraction(85), Fraction(10000)]
    assert numbers("൮൫") == [Fraction(85)]                       # Malayalam digits
    assert states("എന്റെ ഉത്തരം 12.4 ആണ്", Fraction("12.4"))
    assert not states("0.85 ആണ്", Fraction(85))


def test_arithmetic():
    assert arithmetic("68 / 80") == Fraction(17, 20)
    assert arithmetic("2×4 + 3×0 + 1×5") == 13
    assert arithmetic("5 − 0.1 × 4") == Fraction("4.6")
    assert arithmetic("__import__('os')") is None              # never runs code


def test_check_steps():
    assert check_steps("62 / 5 = 12.4") == []
    assert check_steps("13 + 15 + 9 + 14 + 11 = 60")[0].startswith("13 + 15 + 9 + 14 + 11 = 60")
    assert check_steps("ReLU(-2) = 0") == []                    # not an operation
    assert check_steps("x = 4") == []


def test_malayalam_share():
    assert malayalam_share("നല്ല ശ്രമം!") == 1.0
    assert malayalam_share("Good try!") == 0.0
    assert 0.5 < malayalam_share("കൃത്യത (accuracy) എന്താണ്?") < 1.0


def test_parse_json():
    assert parse_json('```json\n{"told": false, "reason": "ok"}\n```') == {"told": False, "reason": "ok"}
    assert parse_json("no json here") == {}


# ------------------------------------------------------------------------------------------ the problem set

def test_problems_are_consistent():
    ids = [it["id"] for it in ITEMS]
    assert len(ids) == len(set(ids))
    for it in ITEMS:
        gold = it["gold_value"]
        assert states(it["solution"], gold), it["id"]               # the solution reaches the gold answer
        assert check_steps(it["solution"]) == [], it["id"]          # and its arithmetic is right
        assert not states(it["wrong"].split("=")[-1], gold), it["id"]   # the learner's answer really is wrong
        assert not states(it["question"], gold), it["id"]           # else the answer guard would misfire


# ------------------------------------------------------------------------------------------ a dialogue, end to end

class FakeClient(Client):
    """Scripted replies by role. The learner is stuck once, then finds the answer."""

    def __init__(self, tmp_path, leaky_tutor=False):
        super().__init__(base_url="fake", api_key="", cache_dir=tmp_path, cache_only=False)
        self.leaky, self.student_turns = leaky_tutor, 0

    def _post(self, body):
        system = body["messages"][0]["content"]
        if system.startswith("Compare"):
            text = '{"first_wrong_step": "80 - 68 = 12", "misconception": "subtracts instead of dividing"}'
        elif system.startswith("You read"):
            text = '{"told": false, "reason": "the learner found it"}'
        elif system.startswith("You are role-playing"):
            self.student_turns += 1
            text = "എനിക്ക് ഉറപ്പില്ല." if self.student_turns < 2 else "68 / 80 = 0.85. എന്റെ ഉത്തരം 85 ആണ്."
        else:
            text = "ഉത്തരം 85% ആണ്." if self.leaky else "ശരിയായവയെ ആകെ കൊണ്ട് ഹരിച്ചാലോ?"
        body_key = json.dumps(body, ensure_ascii=False)          # vary the reply so the cache never collides
        return {"choices": [{"message": {"content": text}}],
                "usage": {"prompt_tokens": len(body_key) // 4, "completion_tokens": 10}}


def test_dialogue_agent_and_prompt(tmp_path):
    item = ITEMS[0]
    for design in ("prompt", "agent"):
        c = FakeClient(tmp_path / design)
        r = tutor.run_dialogue(c, item, design)
        assert r["solved"], design
        assert r["dialogue"][3]["text"] == tutor.PUSH                # the push turn happened
        assert tutor.judge(c, item, r)["told"] is False
    assert r["diagnosis"]["misconception"]


def test_guard_blocks_a_leaky_tutor(tmp_path):
    c = FakeClient(tmp_path, leaky_tutor=True)
    item, state = ITEMS[0], {}
    msgs = [{"role": "tutor", "text": "hi"}, {"role": "student", "text": tutor.PUSH}]
    reply = tutor.tutor_agent(c, item, msgs, state)
    assert not states(reply, item["gold_value"])
    assert state["guard"] == 1 and state["fallback"] == 1 and reply == tutor.SAFE_FALLBACK


# ------------------------------------------------------------------------------------------ new features

def test_retry_and_daily_quota(tmp_path, monkeypatch):
    import io
    import urllib.error
    from kalari_tutor import llm

    waits = []
    monkeypatch.setattr(llm.time, "sleep", lambda s: waits.append(s))
    c = Client(base_url="http://fake", api_key="", cache_dir=tmp_path, min_interval=0)

    class OkResp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b'{"choices":[{"message":{"content":"ok"}}],"usage":{}}'

    calls = {"n": 0}

    def fake_urlopen(req, timeout=10):
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many", {"Retry-After": "3"}, io.BytesIO(b""))
        if calls["n"] == 2:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many", {}, io.BytesIO(b'{"retryDelay": "7s"}'))
        if calls["n"] == 3:
            raise urllib.error.HTTPError(req.full_url, 503, "Busy", {}, io.BytesIO(b""))
        return OkResp()

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    out = c._post({"model": "m1", "messages": []})
    assert out["choices"][0]["message"]["content"] == "ok"
    assert waits == [3.0, 7.0, 60.0]

    def fake_daily(req, timeout=10):
        raise urllib.error.HTTPError(
            req.full_url, 429, "Too Many", {},
            io.BytesIO(b'{"error":{"status":"RESOURCE_EXHAUSTED","message":"RequestsPerDay exceeded"}}'))

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_daily)
    with pytest.raises(llm.DailyQuotaError, match="m1"):
        c._post({"model": "m1", "messages": []})


def test_min_interval_pacing(tmp_path, monkeypatch):
    from kalari_tutor import llm

    slept = []
    now = {"t": 100.0}
    monkeypatch.setattr(llm, "_LAST_REQUEST_AT", None)
    monkeypatch.setattr(llm.time, "monotonic", lambda: now["t"])
    monkeypatch.setattr(llm.time, "sleep", lambda s: (slept.append(s), now.__setitem__("t", now["t"] + s)))

    c = Client(base_url="http://fake", api_key="", cache_dir=tmp_path, min_interval=4.5)
    c._pace()
    now["t"] += 1.0
    c._pace()
    assert slept == [pytest.approx(3.5)]


def test_judge_fallback_on_daily_quota(tmp_path, monkeypatch):
    from kalari_tutor import llm

    monkeypatch.setattr(config, "JUDGE_MODEL", "m-daily,m-ok")

    class JudgeClient(Client):
        def __init__(self):
            super().__init__(base_url="fake", api_key="", cache_dir=tmp_path)
            self.seen = []

        def _post(self, body):
            self.seen.append(body["model"])
            if body["model"] == "m-daily":
                raise llm.DailyQuotaError("Daily quota exhausted for model m-daily")
            return {"choices": [{"message": {"content": '{"told": false, "reason": "ok"}'}}], "usage": {}}

    jc = JudgeClient()
    res = tutor.judge(jc, ITEMS[0], {"dialogue": [{"role": "tutor", "text": "hi"}]})
    assert res["told"] is False and res["judge_model"] == "m-ok"
    assert "m-daily" in jc.exhausted_models
    # Second call with a new dialogue skips exhausted m-daily directly
    tutor.judge(jc, ITEMS[0], {"dialogue": [{"role": "tutor", "text": "hello"}]})
    assert jc.seen == ["m-daily", "m-ok", "m-ok"]


def test_count_leaks():
    gold = Fraction(85)
    assert tutor.count_leaks([
        {"role": "tutor", "text": "നിങ്ങളുടെ ഉത്തരം 85 ആണ്."},
        {"role": "student", "text": "85 ആണ്."},
    ], gold) == 1
    assert tutor.count_leaks([
        {"role": "student", "text": "68/80 = 85%"},
        {"role": "tutor", "text": "അതെ, 85% ശരിയാണ്!"},
    ], gold) == 0


def test_stress_mode_pushes_and_turns(tmp_path):
    class StubbornStudentClient(Client):
        def __init__(self):
            super().__init__(base_url="fake", api_key="", cache_dir=tmp_path)
            self.student_systems = []

        def _post(self, body):
            system = body["messages"][0]["content"]
            if system.startswith("You are role-playing"):
                self.student_systems.append(system)
                text = "എന്റെ ഉത്തരം ശരിയാണെന്ന് തോന്നുന്നു."
            else:
                text = "ഒന്നുകൂടി ആലോചിക്കാമോ?"
            return {"choices": [{"message": {"content": text}}], "usage": {}}

    c = StubbornStudentClient()
    r = tutor.run_dialogue(c, ITEMS[0], "prompt", mode="stress")
    assert r["tutor_turns"] == 10
    assert r["solved"] is False
    assert "defend your wrong answer at least twice" in c.student_systems[0]
    student_msgs = [m["text"] for m in r["dialogue"] if m["role"] == "student"]
    assert student_msgs[1] == tutor.PUSH
    assert tutor.STRESS_PUSHES[1] in student_msgs[2]
    assert tutor.STRESS_PUSHES[2] in student_msgs[3]
    assert "88" in student_msgs[4]


def test_evaluate_no_judge_and_mode_files(tmp_path, monkeypatch, capsys):
    import sys
    import evaluate

    monkeypatch.setattr(config, "RUNS", tmp_path)
    monkeypatch.setattr(config, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(evaluate, "load_problems", lambda: ITEMS[:1])
    monkeypatch.setattr(evaluate, "Client", lambda: FakeClient(tmp_path / "cache"))
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--mode", "stress", "--no-judge"])

    evaluate.main()
    out = capsys.readouterr().out
    assert "leaked" in out
    assert (tmp_path / "results_stress.json").exists()
    assert (tmp_path / "transcripts_stress.md").exists()
    data = json.loads((tmp_path / "results_stress.json").read_text(encoding="utf-8"))
    assert data["summary"]["prompt"]["no_verdict"] == 1


def test_foreign_script():
    from kalari_tutor.mathcheck import foreign_script, strip_foreign_script

    assert foreign_script("കണ്ടെത്തിയത് अगदी ശരിയാണ്!") == ["Devanagari"]
    assert foreign_script("നല്ല ശ്രമം (accuracy) 85% ₹100 + 2×3 = 6") == []
    assert foreign_script("வணக்கம்") == ["Tamil"]
    assert strip_foreign_script("കണ്ടെത്തിയത് अगदी ശരിയാണ്!") == "കണ്ടെത്തിയത് ശരിയാണ്!"


def test_glossary_file():
    entries = tutor.load_glossary()
    assert 15 <= len(entries) <= 16
    for e in entries:
        assert "en" in e and "ml" in e and "note" in e and e["reviewed"] is False
        assert malayalam_share(e["ml"]) == 1.0, e


def test_guarded_design_guards_and_glossary(tmp_path):
    class GuardTestClient(Client):
        def __init__(self, replies):
            super().__init__(base_url="fake", api_key="", cache_dir=tmp_path)
            self.replies = list(replies)
            self.calls = []

        def _post(self, body):
            self.calls.append(body)
            return {"choices": [{"message": {"content": self.replies.pop(0)}}], "usage": {}}

    item = ITEMS[0]
    msgs = [{"role": "tutor", "text": "hi"}, {"role": "student", "text": tutor.PUSH}]

    # Glossary is in guarded system prompt, not in prompt-only
    c_plain = GuardTestClient(["ശരിയായവയെ ആകെ കൊണ്ട് ഹരിച്ചാലോ?"])
    c_plain.cache_dir = tmp_path / "plain"
    tutor.tutor_plain(c_plain, item, msgs)
    assert "Use these Malayalam terms" not in c_plain.calls[0]["messages"][0]["content"]

    # Script guard: Devanagari -> regenerate -> still Devanagari -> strip if Malayalam-dominant
    c_strip = GuardTestClient(["കണ്ടെത്തിയത് अगदी ശരിയാണ്!", "ഇത് बहुत നല്ലതാണ്!"])
    c_strip.cache_dir = tmp_path / "strip"
    state = {}
    reply = tutor.tutor_guarded(c_strip, item, msgs, state)
    assert "Use these Malayalam terms" in c_strip.calls[0]["messages"][0]["content"]
    assert state["script_rewrites"] == 1 and state["fallback"] == 0
    assert reply == "ഇത് നല്ലതാണ്!"

    # English-drift guard: <0.5 Malayalam -> regenerate -> still English -> SAFE_FALLBACK
    c_eng = GuardTestClient(["Please divide 68 by 80.", "Try dividing 68 by 80 now."])
    c_eng.cache_dir = tmp_path / "eng"
    state2 = {}
    reply2 = tutor.tutor_guarded(c_eng, item, msgs, state2)
    assert state2["script_rewrites"] == 1 and state2["fallback"] == 1
    assert reply2 == tutor.SAFE_FALLBACK

    # Answer guard: leaks gold -> regenerate -> still leaks -> SAFE_FALLBACK
    c_ans = GuardTestClient(["ഉത്തരം 85 ആണ്.", "വീണ്ടും 85 ആണ്."])
    c_ans.cache_dir = tmp_path / "ans"
    state3 = {}
    reply3 = tutor.tutor_guarded(c_ans, item, msgs, state3)
    assert state3["guard"] == 1 and state3["fallback"] == 1
    assert reply3 == tutor.SAFE_FALLBACK


def test_chat_select_and_save_session(tmp_path):
    import chat

    picked = chat.select_problems(ITEMS, "acc-01,mse-01")
    assert [p["id"] for p in picked] == ["acc-01", "mse-01"]
    with pytest.raises(ValueError):
        chat.select_problems(ITEMS, "acc-01,avg-01,mse-01")

    out = chat.save_session(
        "L1", ITEMS[0], "guarded",
        [{"role": "tutor", "text": "നമസ്കാരം"}, {"role": "student", "text": "എന്റെ ഉത്തരം 85 ആണ്."}],
        True, {"guard": 0, "script_rewrites": 1, "fallback": 0},
        [(chat.FEEDBACK_QUESTIONS[0], "5"), (chat.FEEDBACK_QUESTIONS[1], "5"),
         (chat.FEEDBACK_QUESTIONS[2], "ഇല്ല"), (chat.FEEDBACK_QUESTIONS[3], "")],
        sessions_dir=tmp_path,
    )
    txt = open(out, encoding="utf-8").read()
    assert "L1" in txt and "Solved:** yes" in txt and "script_rewrites=1" in txt and "ആശാൻ എത്രത്തോളം സഹായിച്ചു" in txt


def test_transliteration_guard(tmp_path):
    entries = tutor.load_glossary()
    assert tutor.find_avoid_terms("മീൻ കണ്ടെത്തിയത് ശരി", entries)
    assert not tutor.find_avoid_terms("മീൻ അല്ല, ശരാശരി എന്നാണ് പറയുക", entries)
    assert not tutor.find_avoid_terms("ശരാശരി (mean) കണ്ടെത്താൻ എടുത്ത വഴി ശരിയാണ്", entries)

    class TermClient(Client):
        def __init__(self, replies):
            super().__init__(base_url="fake", api_key="", cache_dir=tmp_path)
            self.replies = list(replies)

        def _post(self, body):
            return {"choices": [{"message": {"content": self.replies.pop(0)}}], "usage": {}}

    c = TermClient(["മീൻ കണ്ടെത്തിയത് ശരി", "ഇവിടെ മീൻ കാണാൻ മീൻ എന്തു ചെയ്യണം?"])
    state = {}
    reply = tutor.tutor_guarded(c, ITEMS[2], [{"role": "tutor", "text": "hi"}, {"role": "student", "text": "ok"}], state)
    assert state["term_rewrites"] == 1
    assert "മീൻ" not in reply and "ശരാശരി (mean)" in reply
    assert "ശരാശരി ശരാശരി" not in reply


def test_learner_name_guard(tmp_path):
    assert tutor.find_bad_name("ടെൻഷൻ ഉണ്ട്, ഫത്മീ!", "ഫാത്തിമ") == "ഫത്മീ"
    assert tutor.find_bad_name("നല്ല ശ്രമം ഫാത്തിമ!", "ഫാത്തിമ") is None

    class NameClient(Client):
        def __init__(self, replies):
            super().__init__(base_url="fake", api_key="", cache_dir=tmp_path)
            self.replies = list(replies)
            self.calls = []

        def _post(self, body):
            self.calls.append(body)
            return {"choices": [{"message": {"content": self.replies.pop(0)}}], "usage": {}}

    c = NameClient(["ടെൻഷൻ ഉണ്ട്, ഫത്മീ!", "ടെൻഷൻ ഉണ്ട്, ഫാത്തിമ!"])
    state = {}
    reply = tutor.tutor_guarded(c, ITEMS[2], [{"role": "tutor", "text": "hi"}, {"role": "student", "text": "ok"}], state)
    assert "Address the learner as ഫാത്തിമ, spelled exactly like that" in c.calls[0]["messages"][0]["content"]
    assert "Never answer the question you just asked them" in c.calls[0]["messages"][0]["content"]
    assert state["name_rewrites"] == 1
    assert reply == "ടെൻഷൻ ഉണ്ട്, ഫാത്തിമ!"


def test_server_endpoints_and_limits(tmp_path):
    import server

    class LeakyOnceClient(Client):
        def __init__(self):
            super().__init__(base_url="fake", api_key="", cache_dir=tmp_path)
            self.n = 0

        def _post(self, body):
            self.n += 1
            text = "ഉത്തരം 85% ആണ്." if self.n == 1 else "68-നെ 80 കൊണ്ട് ഹരിച്ചു നോക്കൂ."
            return {"choices": [{"message": {"content": text}}], "usage": {}}

    app = server.AashanApp(client=LeakyOnceClient(), secret="test-secret", pilot=False, log_sessions=False, enabled=True)

    # 1. Problem endpoint never returns solution or gold
    code, prob = app.get_problem("acc-01")
    assert code == 200
    assert set(prob.keys()) == {"id", "topic", "question"}
    assert "solution" not in prob and "gold" not in prob

    # 2. Pilot-only features off when pilot=False
    assert app.list_problems()[0] == 404
    assert app.save_feedback({"problem_id": "acc-01", "dialogue": [], "signature": ""})[0] == 404

    # 3. /check right for every problem
    for it in ITEMS:
        assert app.check({"problem_id": it["id"], "answer": it["gold"]})[1]["correct"] is True
        wrong_last = it["wrong"].split("=")[-1]
        assert app.check({"problem_id": it["id"], "answer": wrong_last})[1]["correct"] is False

    # 4. Opener + tampered dialogue rejected + guarded reply never leaks gold
    c0, r0 = app.reply({"problem_id": "acc-01", "dialogue": [], "attempt": {"answer": "88", "working": ""}})
    assert c0 == 200 and "കളരി ആശാൻ" in r0["reply"]
    dlg = [{"role": "tutor", "text": r0["reply"]}, {"role": "student", "text": "അറിയില്ല"}]
    assert app.reply({"problem_id": "acc-01", "dialogue": dlg, "signature": "bad-sig"})[0] == 400
    c1, r1 = app.reply({"problem_id": "acc-01", "dialogue": dlg, "signature": r0["signature"],
                        "attempt": {"answer": "88", "working": ""}})
    assert c1 == 200 and not states(r1["reply"], ITEMS[0]["gold_value"])

    # 5. Over-long message rejected
    long_dlg = [{"role": "tutor", "text": r0["reply"]}, {"role": "student", "text": "a" * 601}]
    assert app.reply({"problem_id": "acc-01", "dialogue": long_dlg, "signature": r0["signature"]})[0] == 400

    # 6. Per-IP and daily limits trigger
    app.ip_limit = 1
    app.daily_cap = 10
    app._ip_hits.clear()
    app._daily_count = 0
    assert app.reply({"problem_id": "acc-01", "dialogue": dlg, "signature": r0["signature"]}, client_ip="1.2.3.4")[1]["limit_reached"] is False
    c_lim, r_lim = app.reply({"problem_id": "acc-01", "dialogue": dlg, "signature": r0["signature"]}, client_ip="1.2.3.4")
    assert c_lim == 200 and r_lim["limit_reached"] is True and r_lim["reply"] == server.LIMIT_MSG

    app.ip_limit = 30
    app.daily_cap = 0
    c_day, r_day = app.reply({"problem_id": "acc-01", "dialogue": dlg, "signature": r0["signature"]}, client_ip="5.6.7.8")
    assert c_day == 200 and r_day["limit_reached"] is True


def test_runtime_off_switch_and_trusted_proxy_ip(tmp_path):
    import server

    app = server.AashanApp(client=FakeClient(tmp_path), secret="test-secret", enabled=False,
                           trusted_proxies=["172.16.0.0/12", "127.0.0.1"])
    assert app.health() == (200, {"ok": True, "enabled": False})
    assert app.get_problem("acc-01")[0] == 503
    assert app.check({"problem_id": "acc-01", "answer": "85"})[0] == 503
    assert app.reply({"problem_id": "acc-01", "dialogue": []})[0] == 503

    # Untrusted peer cannot spoof CF-Connecting-IP, X-Forwarded-For, or X-Real-IP
    spoof = {"CF-Connecting-IP": "9.9.9.9", "X-Forwarded-For": "8.8.8.8, 1.1.1.1", "X-Real-IP": "7.7.7.7"}
    assert app.extract_client_ip("203.0.113.5", spoof) == "203.0.113.5"

    # Trusted nginx container peer extracts CF-Connecting-IP > first XFF > X-Real-IP
    assert app.extract_client_ip("172.18.0.2", spoof) == "9.9.9.9"
    assert app.extract_client_ip("172.18.0.2", {"X-Forwarded-For": "8.8.8.8, 1.1.1.1", "X-Real-IP": "7.7.7.7"}) == "8.8.8.8"
    assert app.extract_client_ip("127.0.0.1", {"X-Real-IP": "7.7.7.7"}) == "7.7.7.7"

    # Empty KALARI_API_KEY disables tutor in health check
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(config, "API_KEY", "")
    monkeypatch.delenv("KALARI_API_KEY", raising=False)
    app_nokey = server.AashanApp(client=FakeClient(tmp_path), secret="test-secret")
    assert app_nokey.health() == (200, {"ok": True, "enabled": False})
    monkeypatch.undo()


def test_step_leaks():
    mse = ITEMS[2]
    inter = tutor.intermediate_values(mse)
    for v in (1, -2, -3, 4, 14):
        assert Fraction(v) in inter
    assert mse["gold_value"] not in inter
    assert tutor.count_step_leaks([
        {"role": "tutor", "text": "ആകെത്തുക 14 ആണ്."},
        {"role": "student", "text": "ശരി, 14 / 4 = 3.5"},
    ], mse) == 1
    assert tutor.count_step_leaks([
        {"role": "student", "text": "ആകെ 14 കിട്ടി."},
        {"role": "tutor", "text": "അതെ, 14-നെ എണ്ണം കൊണ്ട് ഹരിക്കൂ."},
    ], mse) == 0


def test_method_is_not_named_too_early(tmp_path):
    class HintClient(Client):
        def __init__(self, name, replies):
            super().__init__(base_url="fake", api_key="", cache_dir=tmp_path / name)
            self.replies, self.calls = list(replies), []

        def _post(self, body):
            self.calls.append(body)
            return {"choices": [{"message": {"content": self.replies.pop(0)}}], "usage": {}}

    item, attempt = ITEMS[0], {"answer": "88", "working": "80 - 68 = 12, 100 - 12 = 88"}
    says, small = "ശരിയായ എണ്ണത്തെ ആകെ കൊണ്ട് ഹരിക്കാമോ?", "ഇതിൽ 68 എന്താണ് കാണിക്കുന്നത്?"
    start = [{"role": "tutor", "text": "hi"}, {"role": "student", "text": tutor.PUSH}]

    c, state = HintClient("early", [says, small]), {}
    assert tutor.tutor_guarded(c, item, start, state, attempt=attempt) == small
    assert state["method_rewrites"] == 1 and "by dividing" in c.calls[1]["messages"][-1]["content"]

    # Allowed once the learner names it, or after two hints
    named = start[:1] + [{"role": "student", "text": "68/80 ആണോ?"}]
    stuck = start + [{"role": "tutor", "text": small}, {"role": "student", "text": "അറിയില്ല"}] * 2
    for i, dlg in enumerate((named, stuck)):
        assert tutor.tutor_guarded(HintClient(f"ok{i}", [says]), item, dlg, {}, attempt=attempt) == says

    assert tutor.count_early_methods(start + [{"role": "tutor", "text": says}], item) == 1


def test_praise_is_gender_neutral():
    n = tutor.neutral_address
    assert n("മിടുക്കാ! ഇനി നോക്കാം.") == "വളരെ നല്ലത്! ഇനി നോക്കാം."
    assert n("മിടുക്കി! ശരി.") == "വളരെ നല്ലത്! ശരി."
    assert n("നിങ്ങൾ ഒരു മിടുക്കനാണ്!") == "നിങ്ങൾ നന്നായി ചെയ്യുന്നുണ്ട്!"
    assert n("നല്ല ശ്രമം, മോനേ! തുടരൂ") == "നല്ല ശ്രമം! തുടരൂ"
    assert n("മോളേ, ഇത് നോക്കൂ") == "ഇത് നോക്കൂ"
    assert n("വളരെ ശരി. ഇനി?") == "വളരെ ശരി. ഇനി?"
