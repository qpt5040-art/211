"""좌표 찍기 + 시작/정지 창. 실행: python dosa_gui.py (dosa_bot.py와 같은 폴더)"""
import ctypes, glob, json, os, sys, threading, time
import tkinter as tk
from tkinter import messagebox, ttk
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)  # 화면 배율에 의한 좌표 어긋남 방지
except Exception:
    pass
import mss, keyboard, cv2, numpy as np

# exe면 exe가 있는 폴더, 아니면 이 파일의 폴더 (이미지를 읽기 전에 이동)
os.chdir(os.path.dirname(os.path.abspath(sys.executable if getattr(sys, "frozen", False) else __file__)))
import dosa_bot as B
import dosa_enter as E
import dosa_revive as R
SAVE = "route.json"
data = {"route": [[] for _ in range(10)], "boxes": {}}
if os.path.exists(SAVE):
    with open(SAVE, encoding="utf-8") as f:
        data.update(json.load(f))

stop = threading.Event()
worker = None

root = tk.Tk()
root.title("도사 이동 매크로")
root.attributes("-topmost", True)
cave = tk.IntVar(value=1)
loop_from = tk.IntVar(value=data.get("loop", [1, 9])[0])
loop_to = tk.IntVar(value=data.get("loop", [1, 9])[1])
status = tk.StringVar(value="F8: 현재 위치 추가 / F12: 정지")
use_heal = tk.BooleanVar(value=False)
repeat = tk.BooleanVar(value=False)

def save():
    with open(SAVE, "w", encoding="utf-8") as f:
        json.dump(data, f)

shown = None   # 지금 강조한 (굴, 좌표 번호)

def refresh():
    global shown
    shown = None
    lst.delete(0, tk.END)
    for i, (x, y) in enumerate(data["route"][cave.get() - 1], 1):
        lst.insert(tk.END, f" {i:>3}.   ({x}, {y})")

def selected():
    sel = lst.curselection()
    return sel[0] if sel else None

def select(i):
    lst.selection_clear(0, tk.END)
    if 0 <= i < lst.size():
        lst.selection_set(i)
        lst.see(i)

def insert_point(pos):
    """선택한 좌표 바로 뒤에 넣음. 선택이 없으면 맨 끝"""
    pts = data["route"][cave.get() - 1]
    i = selected()
    i = len(pts) if i is None else i + 1
    pts.insert(i, list(pos))
    save(); refresh(); select(i)
    status.set(f"{cave.get()}굴 {i + 1}번에 {tuple(pos)} 추가")

def highlight():
    """이동 중인 좌표를 색으로 표시하고 그 위치로 스크롤"""
    global shown
    now = (cave.get(), B.POINT_NOW) if worker and worker.is_alive() and B.POINT_NOW is not None else None
    if now == shown:
        return
    for i in range(lst.size()):
        lst.itemconfig(i, bg="white", fg="black")
    if now and now[0] == B.CAVE_NOW and now[1] < lst.size():
        lst.itemconfig(now[1], bg="#ffd54f", fg="black")
        lst.see(min(now[1] + 3, lst.size() - 1))   # 다음 좌표도 보이게
        lst.see(now[1])
    shown = now

def apply_boxes():
    for name, box in data["boxes"].items():
        setattr(B, name, box)

def add_point():
    if worker and worker.is_alive():
        return
    if any(v is None for v in B.DIGITS.values()):
        return status.set("digits 폴더에 0~9 이미지가 필요해요")
    apply_boxes()
    with mss.mss() as sct:
        pos = B.read_pos(sct)
    if pos is None:
        return status.set("좌표를 못 읽었어요. X, Y 영역을 다시 지정하세요")
    insert_point(pos)

def typed():
    try:
        return int(ex.get()), int(ey.get())
    except ValueError:
        status.set("X, Y에 숫자를 입력하세요")

def add_typed(event=None):
    pos = typed()
    if pos:
        insert_point(pos)
        ex.delete(0, tk.END); ey.delete(0, tk.END); ex.focus()

def learn_digits():
    """입력한 좌표와 화면의 숫자를 짝지어 digits 그림 저장"""
    pos = typed()
    if not pos:
        return
    apply_boxes()
    os.makedirs("digits", exist_ok=True)
    with mss.mss() as sct:
        for value, box in zip(pos, (B.X_BOX, B.Y_BOX)):
            img = cv2.cvtColor(np.array(sct.grab(box)), cv2.COLOR_BGRA2GRAY)
            mask = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
            cols = np.concatenate(([False], mask.any(axis=0), [False]))
            edges = np.flatnonzero(cols[1:] != cols[:-1]).reshape(-1, 2)
            text = str(value).zfill(4)
            if len(edges) != len(text):
                return status.set("숫자를 못 나눴어요. 숫자 4자리만 딱 맞게 영역을 다시 지정하세요")
            rows = np.flatnonzero(mask.any(axis=1))
            for ch, (a, b) in zip(text, edges):
                cut = img[max(rows[0] - 1, 0):rows[-1] + 2, max(a - 1, 0):b + 1]
                cv2.imwrite(f"digits/{ch}.png", cut)
                B.DIGITS[ch] = cut
    left = [d for d, t in B.DIGITS.items() if t is None]
    status.set(f"저장 완료. 남은 숫자: {', '.join(left) or '없음'}")

def delete_point():
    i = selected()
    if i is not None:
        del data["route"][cave.get() - 1][i]
        save(); refresh(); select(min(i, lst.size() - 1))

def pick_box(name):
    """화면을 드래그해서 영역 지정 (주 모니터)"""
    top = tk.Toplevel(root)
    top.attributes("-fullscreen", True, "-alpha", 0.3, "-topmost", True)
    cv = tk.Canvas(top, cursor="crosshair", bg="gray", highlightthickness=0)
    cv.pack(fill="both", expand=True)
    start = []
    def down(e):
        start[:] = [e.x_root, e.y_root, e.x, e.y]
    def drag(e):
        cv.delete("r")
        cv.create_rectangle(start[2], start[3], e.x, e.y, outline="red", width=2, tags="r")
    def up(e):
        box = {"left": min(start[0], e.x_root), "top": min(start[1], e.y_root),
               "width": abs(e.x_root - start[0]), "height": abs(e.y_root - start[1])}
        top.destroy()
        if box["width"] > 3 and box["height"] > 3:
            data["boxes"][name] = box
            save()
            status.set("영역을 저장했어요")
    cv.bind("<ButtonPress-1>", down)
    cv.bind("<B1-Motion>", drag)
    cv.bind("<ButtonRelease-1>", up)
    top.bind("<Escape>", lambda e: top.destroy())

SETTINGS = [("STOP_COUNT", "몹 몇 마리부터 정지", int, 1),
            ("MON_RANGE", "몹 감지 범위(칸)", int, 1),
                        ("ITEM_RANGE", "아이템 줍기 범위(칸, 0=안 주움)", int, 0),
            ("PICKUP_KEY", "줍기 키", str, ""),
            ("CLEAR_SECONDS", "몹 사라진 뒤 대기(초)", float, 0),
            ("MATCH", "그림 인식 기준(0.5~1)", float, 0.5),
            ("TILE", "한 칸 크기(픽셀)", int, 8),
                        ("MOVE_DELAY", "이동 간격(초, 작을수록 빠름)", float, 0.02),
            ("RECHECK_SECONDS", "다음 몹 인식까지(초, 0=바로)", float, 0),
            ("AUTO_START", "1굴 재입장 자동 시작(초, 0=끔)", float, 0),
            ("END_WAIT", "굴 끝 아이템 확인 대기(초, 0=끔)", float, 0),
            ("MAX_WAIT", "몹 정지 최대(초, 0=끔)", float, 0),
            ("ESCAPE_SECONDS", "그 후 이동 시간(초)", float, 0.5)]
entries = {}
data.setdefault("settings", {})

def apply_settings():
    for name, label, kind, low in SETTINGS:
        try:
            value = kind(entries[name].get())
            if value == "" or value < low or (name == "MATCH" and value > 1):
                raise ValueError
        except ValueError:
            status.set(f"'{label}' 값을 확인하세요")
            return False
        setattr(B, name, value)
        data["settings"][name] = value
    save()
    status.set("설정을 적용했어요")
    return True

def test_read():
    if any(v is None for v in B.DIGITS.values()):
        return status.set("숫자 0~9를 먼저 모두 배우세요")
    apply_boxes()
    with mss.mss() as sct:
        x, y = B.read_number(sct, B.X_BOX), B.read_number(sct, B.Y_BOX)
    status.set(f"읽은 값  X={x}  Y={y}")

def check_match():
    """지금 화면에서 그림별 최고 점수를 보여주고, 찾은 곳에 네모를 그림"""
    if not apply_settings():
        return
    apply_boxes()
    root.withdraw(); root.update(); root.after(500)
    root.update()
    with mss.mss() as sct:
        shot = cv2.cvtColor(np.array(sct.grab(B.GAME_BOX)), cv2.COLOR_BGRA2BGR)
    root.deiconify()
    gray = cv2.cvtColor(shot, cv2.COLOR_BGR2GRAY)
    lines = []
    for path in sorted(glob.glob("monsters/*.png") + glob.glob("items/*.png") + glob.glob("me/*.png")):
        t = cv2.imread(path, 0)
        if t is None or t.shape[0] > gray.shape[0] or t.shape[1] > gray.shape[1]:
            lines.append(f"{path}: 못 읽음 또는 영역보다 큼")
            continue
        _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(gray, t, cv2.TM_CCOEFF_NORMED))
        h, w = t.shape
        lines.append(f"{path}: {score:.2f}  ({w}x{h})")
        if score >= B.MATCH:
            cv2.rectangle(shot, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(shot, os.path.basename(path), (x, max(y - 4, 12)), 0, 0.5, (0, 0, 255), 1)
    cv2.imwrite("check.png", shot)
    with open("check.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    os.startfile("check.png")
    os.startfile("check.txt")

data.setdefault("skills", [])

def check_keys(text):
    for t in text.split():
        if t.startswith("@"):
            if not 0 <= float(t[1:]) <= 60:
                raise ValueError
            continue
        names = [t.split(":", 1)[1]] if t.startswith(("down:", "up:")) else t.split("+")
        if any(n not in B.pydirectinput.KEYBOARD_MAPPING or n in ("f8", "f9", "f11", "f12")
               for n in names):
            raise ValueError
    if not text:
        raise ValueError

def skill_window():
    top = tk.Toplevel(root)
    top.title("굴 스킬 설정")
    top.attributes("-topmost", True)
    box = tk.Listbox(top, width=58, height=8, exportselection=False)
    box.grid(row=0, column=0, columnspan=2, padx=8, pady=4)
    labels = ["굴 번호", "키 순서", "입장 후 몇 초", "반복 간격 초 (0=한 번)",
              "키 사이 간격(초)", "누르는 시간(초)", "연속 횟수",
              "좌표 X (비우면 시간 기준)", "좌표 Y"]
    defaults = [cave.get(), "", 1, 0, 0.15, 0.05, 1, "", ""]
    sel = lst.curselection()     # 좌표 목록에서 고른 좌표가 있으면 채워 줌
    if sel:
        defaults[7:] = data["route"][cave.get() - 1][sel[0]]
    inputs = []
    for row, (label, value) in enumerate(zip(labels, defaults), 1):
        tk.Label(top, text=label).grid(row=row, column=0, sticky="w", padx=8)
        e = tk.Entry(top, width=24)
        e.insert(0, str(value))
        e.grid(row=row, column=1, sticky="w", padx=8)
        inputs.append(e)
    def show():
        box.delete(0, tk.END)
        for sk in data["skills"]:
            c, k, after, every = sk[:4]
            tail = f"{every:g}초마다" if every else "한 번"
            where = f"({sk[7]}, {sk[8]}) 도착 " if len(sk) >= 9 and sk[7] >= 0 else "입장 "
            box.insert(tk.END, f"{c}굴 [{k}] {where}{after:g}초 뒤 {tail}")
    def read():
        try:
            c, keys = int(inputs[0].get()), inputs[1].get().strip().lower()
            after, every, gap, hold_time = (float(inputs[i].get()) for i in (2, 3, 4, 5))
            count = int(inputs[6].get())
            check_keys(keys)
            xy = [inputs[7].get().strip(), inputs[8].get().strip()]
            x, y = (int(xy[0]), int(xy[1])) if any(xy) else (-1, -1)
            if not (1 <= c <= 10 and after >= 0 and (every == 0 or every >= 0.5)
                    and 0 <= gap <= 10 and 0.01 <= hold_time <= 10 and 1 <= count <= 50):
                raise ValueError
        except (ValueError, IndexError):
            messagebox.showinfo("알림", "값을 확인하세요", parent=top)
            return None
        return [c, keys, after, every, gap, hold_time, count, x, y]
    def add():
        sk = read()
        if sk:
            data["skills"].append(sk); save(); show()
    def change():
        sel, sk = box.curselection(), read()
        if sel and sk:
            data["skills"][sel[0]] = sk; save(); show()
    def remove():
        if box.curselection():
            del data["skills"][box.curselection()[0]]; save(); show()
    def load(event=None):
        if box.curselection():
            sk = data["skills"][box.curselection()[0]]
            values = sk + [1, 0.15, 0.05, 1][len(sk) - 3:] if len(sk) < 7 else sk[:7]
            values += sk[7:9] if len(sk) >= 9 and sk[7] >= 0 else ["", ""]
            for e, value in zip(inputs, values):
                e.delete(0, tk.END); e.insert(0, str(value))
    box.bind("<<ListboxSelect>>", load)
    buttons = tk.Frame(top); buttons.grid(row=10, column=0, columnspan=2, pady=4)
    for text, cmd in (("추가", add), ("선택 수정", change), ("선택 삭제", remove)):
        tk.Button(buttons, text=text, command=cmd, width=10).pack(side="left", padx=2)
    tk.Label(top, justify="left", fg="gray",
             text="q w e+r : q, w 누른 뒤 e를 누른 채 r\ndown:e r t up:e : e를 누른 채 r, t\n@0.5 : 0.5초 쉬기"
             ).grid(row=11, column=0, columnspan=2, padx=8, pady=4)
    show()

def run_bot():
    try:
        B.main(stop=stop)
        B.STATE = "마지막 굴까지 완료, 정지" if B.FINISHED else "종료됨 (정지했거나 경로 끝)"
    except BaseException as e:
        B.STATE = f"오류: {e!r}"

armed, start_at = False, None   # 완료 뒤 자동 시작 대기

def halt():
    global armed, start_at
    armed, start_at = False, None
    rev_stop.set()
    stop.set()
    set_hunt(False)

def auto_start():
    global armed, start_at
    if not armed or B.AUTO_START <= 0 or (worker and worker.is_alive()):
        return
    if not B.on_first_cave():
        start_at = None
        return
    start_at = start_at or time.time() + B.AUTO_START
    status.set(f"1굴 확인, {max(start_at - time.time(), 0):.0f}초 뒤 자동 시작 (F12 취소)")
    if time.time() >= start_at:
        armed, start_at = False, None
        cave.set(loop_from.get()); refresh()
        start()

hunt_stop, hunter = threading.Event(), None

def hunt():
    """빈 지역 찾아 1굴 입장 → 몹이 있으면 시작"""
    global hunter, hunt_found
    hunt_found = False
    if not apply_settings():
        return
    apply_boxes()
    if B.NET is None:
        return messagebox.showinfo("알림", "model.onnx, model.txt가 필요해요")
    E.MIN_MONSTERS = min_monsters.get()
    E.REOPEN_KEYS = reopen.get().strip().lower()
    try:
        keys = [rev_vars[k].get().strip().lower() for k in ("wrist_off", "wrist")]
        for text in keys + ([start_key.get().strip().lower()] if start_key.get().strip() else []):
            check_keys(text)
        E.REST_SECONDS, E.AFTER_ON = float(rest_time.get()), float(after_on.get())
    except ValueError:
        return messagebox.showinfo("알림", "휴식 설정값을 확인하세요")
    E.WRIST_OFF, E.WRIST_ON = keys
    E.REST, E.START_KEYS = use_rest.get(), start_key.get().strip().lower()
    E.MAX_REST = int(max_rest.get()) if max_rest.get().strip().isdigit() else 0
    save_rest()
    E.EXIT_KEYS = leave.get().strip().lower()
    data["hunt2"] = [E.MIN_MONSTERS, E.REOPEN_KEYS, E.EXIT_KEYS]; save()
    hunt_stop.clear()
    def work():
        global hunt_found
        try:
            hunt_found = E.run(hunt_stop)
        except BaseException as e:
            B.STATE = f"오류: {e!r}"
    hunter = threading.Thread(target=work, daemon=True)
    hunter.start()

hunt_on, hunt_found = False, False

def set_hunt(on):
    """빈 지역 찾기 켜기/끄기"""
    global hunt_on, hunt_found, armed
    if on and ((hunter and hunter.is_alive()) or (worker and worker.is_alive())):
        return status.set("먼저 정지(F12)한 뒤 켜세요")
    hunt_on, hunt_found = on, False
    hunt_button.config(text=f"빈 지역 찾기: {'ON' if on else 'OFF'} (F11)", bg="#1565c0" if on else "#9e9e9e")
    if on:
        armed = False
        hunt()
    else:
        hunt_stop.set()

def hunt_step():
    """켜져 있는 동안: 찾으면 시작, 실패하거나 중간에 멈추면 끔"""
    global hunt_found
    if not hunt_on or (hunter and hunter.is_alive()) or (worker and worker.is_alive()):
        return
    if hunt_found:
        hunt_found = False
        cave.set(loop_from.get()); refresh()
        start()
        if worker and worker.is_alive():
            return
    set_hunt(False)

data.setdefault("revive", {})
use_revive = tk.BooleanVar(value=data["revive"].get("on", False))
rev_vars = {k: tk.StringVar(value=data["revive"].get(k, d)) for k, _, d in R.FIELDS}
rev_stop, reviver, rev_ok, dead_count = threading.Event(), None, False, 0

def save_revive():
    data["revive"] = {k: v.get().strip().lower() for k, v in rev_vars.items()}
    data["revive"]["on"] = use_revive.get()
    save()

rest = data.setdefault("rest", {})
use_rest = tk.BooleanVar(value=rest.get("on", False))
rest_time = tk.StringVar(value=rest.get("time", "300"))
after_on = tk.StringVar(value=rest.get("after", "3"))
start_key = tk.StringVar(value=rest.get("start", ""))

max_rest = tk.StringVar(value=rest.get("max_rest", "0"))
max_revive = tk.StringVar(value=rest.get("max_revive", "3"))
revive_count = 0

def reset_counts():
    """사람이 직접 시작하면 부활 횟수를 다시 셈"""
    global revive_count
    revive_count = 0

def save_rest():
    data["rest"] = {"on": use_rest.get(), "time": rest_time.get(), "after": after_on.get(),
                    "start": start_key.get(), "max_rest": max_rest.get(), "max_revive": max_revive.get()}
    save()

def start_revive():
    """사냥을 멈추고 부활 순서 실행"""
    global reviver, rev_ok
    if reviver and reviver.is_alive():
        return
    try:
        for k, v in rev_vars.items():
            text = v.get().strip().lower()
            if k == "goal":
                int(text.split()[0]), int(text.split()[1])
            elif k == "gap":
                float(text)
            elif text not in ("f5",):
                check_keys(text)
            R.CFG[k] = text
    except (ValueError, IndexError):
        return messagebox.showinfo("알림", "부활 설정값을 확인하세요")
    save_revive()
    apply_boxes()
    R.HP_BOX = data["boxes"].get("HP_BOX")
    stop.set()
    set_hunt(False)
    rev_stop.clear()
    rev_ok = False
    def work():
        global rev_ok
        try:
            if worker:
                worker.join(3)
            rev_ok = R.run(rev_stop)
        except BaseException as e:
            B.STATE = f"오류: {e!r}"
    reviver = threading.Thread(target=work, daemon=True)
    reviver.start()

def revive_step():
    """사냥 중 사망 감지, 부활이 끝나면 빈 지역 찾기 켜기"""
    global dead_count, rev_ok
    if reviver and reviver.is_alive():
        return
    if rev_ok:
        rev_ok = False
        return set_hunt(True)
    if not use_revive.get() or not (hunt_on or (worker and worker.is_alive())):
        dead_count = 0
        return
    R.HP_BOX = data["boxes"].get("HP_BOX")
    with mss.mss() as sct:
        dead_count = dead_count + 1 if R.is_dead(sct) else 0
    if dead_count >= 4:          # 약 1초 넘게 체력바가 비어 있으면
        dead_count = 0
        global revive_count
        limit = int(max_revive.get()) if max_revive.get().strip().isdigit() else 0
        if limit and revive_count >= limit:
            stop.set()
            set_hunt(False)
            B.STOP = None
            B.cast(rev_vars["wrist_off"].get().strip().lower(), 0.3, 0.3)
            B.STATE = f"부활 {revive_count}번을 넘어 멈춥니다"
            return
        revive_count += 1
        B.STATE = f"사망 감지, 부활 {revive_count}번째"
        start_revive()

def write_log():
    """중요한 상태 변화를 시간과 함께 log.txt 에 남김"""
    words = ("지역", "휴식", "쉬어", "부활", "사망", "멈", "완료", "오류", "실패", "못", "종료", "전환")
    last = ""
    while True:
        msg = B.STATE
        key = "".join(c for c in msg if not c.isdigit()) if "초" in msg else msg
        if msg and key != last and "현재 (" not in msg and any(w in msg for w in words):
            last = key
            try:
                if os.path.exists("log.txt") and os.path.getsize("log.txt") > 1_000_000:
                    os.replace("log.txt", "log_old.txt")
                with open("log.txt", "a", encoding="utf-8") as f:
                    f.write(f"{time.strftime('%m-%d %H:%M:%S')}  {msg}\n")
            except OSError:
                pass
        time.sleep(0.1)

def open_log():
    if os.path.exists("log.txt"):
        os.startfile("log.txt")
    else:
        status.set("아직 기록이 없어요")

def show_state():
    global armed
    if worker and worker.is_alive() and B.CAVE_NOW and B.CAVE_NOW != cave.get() and B.CAVE_NOW <= 10:
        cave.set(B.CAVE_NOW)
        refresh()
    if B.FINISHED and not (worker and worker.is_alive()):   # 끝까지 돌면 첫 굴로 되돌림
        B.FINISHED, B.CAVE_NOW = False, None
        armed = not hunt_on
        if hunt_on:          # 켜져 있으면 끝난 뒤 다시 빈 지역을 찾음
            hunt()
        cave.set(loop_from.get())
        refresh()
    if B.STATE:
        status.set(B.STATE)
        if not any(t and t.is_alive() for t in (worker, hunter, reviver)):
            B.STATE = ""
    highlight()
    revive_step()
    hunt_step()
    auto_start()
    root.after(300, show_state)

def start(delay=0):
    global worker
    if not apply_settings():
        return
    if worker and worker.is_alive():
        return
    route = [[tuple(p) for p in pts] for pts in data["route"]]
    lo, hi = loop_from.get(), loop_to.get()
    if lo > hi:
        return messagebox.showinfo("알림", "반복 범위를 확인하세요")
    empty = [i for i in range(lo, hi + 1) if not route[i - 1]]
    if empty:
        return messagebox.showinfo("알림", f"좌표가 없는 굴: {empty}")
    if not lo <= cave.get() <= hi:
        cave.set(lo); refresh()
    data["loop"] = [lo, hi]; save()
    B.LOOP_FROM, B.LOOP_TO = lo - 1, hi - 1
    if not (B.MONSTERS or B.NET) or any(v is None for v in B.DIGITS.values()):
        return messagebox.showinfo("알림", "monsters, digits 폴더 이미지를 확인하세요")
    apply_boxes()
    B.ROUTE = route
    B.REPEAT_CAVES = repeat.get()
    B.SKILLS = [list(sk) for sk in data["skills"]]
    B.START = cave.get() - 1
    B.CAVE_NOW = B.POINT_NOW = None
    if not hasattr(start, "keys"):
        start.keys = (B.HEAL_KEYS, B.BUFF_KEYS)
    B.HEAL_KEYS, B.BUFF_KEYS = start.keys if use_heal.get() else ([], [])
    stop.clear()
    B.START_DELAY = delay
    B.STATE = "3초 안에 게임 창을 클릭하세요" if delay else "시작"
    worker = threading.Thread(target=run_bot, daemon=True)
    worker.start()

FONT = ("맑은 고딕", 10)
root.option_add("*Font", FONT)

def button(parent, text, cmd, **kw):
    b = tk.Button(parent, text=text, command=cmd, **kw)
    b.pack(fill="x", padx=6, pady=1)
    return b

tabs = ttk.Notebook(root); tabs.pack(fill="both", expand=True, padx=4, pady=4)
route_tab, ready_tab, set_tab = (tk.Frame(tabs) for _ in range(3))
for frame, title in ((route_tab, "  좌표  "), (ready_tab, "  준비  "), (set_tab, "  설정  ")):
    tabs.add(frame, text=title)

top_row = tk.Frame(route_tab); top_row.pack(pady=4)
tk.Label(top_row, text="굴").pack(side="left")
tk.Spinbox(top_row, from_=1, to=10, width=3, textvariable=cave, command=refresh,
           state="readonly").pack(side="left", padx=(2, 12))
tk.Label(top_row, text="반복").pack(side="left")
for var, tail in ((loop_from, "~"), (loop_to, "")):
    tk.Spinbox(top_row, from_=1, to=10, width=3, textvariable=var, state="readonly").pack(side="left")
    tk.Label(top_row, text=tail).pack(side="left")

area = tk.Frame(route_tab); area.pack(fill="both", expand=True, padx=6)
bar = tk.Scrollbar(area); bar.pack(side="right", fill="y")
lst = tk.Listbox(area, width=26, height=14, font=("Consolas", 12), activestyle="none",
                 exportselection=False, yscrollcommand=bar.set,
                 selectbackground="#1976d2", selectforeground="white")
lst.pack(side="left", fill="both", expand=True)
bar.config(command=lst.yview)

tk.Label(route_tab, text="좌표를 선택하면 그 뒤에 추가돼요", fg="gray").pack()
row = tk.Frame(route_tab); row.pack(pady=2)
tk.Label(row, text="X").pack(side="left")
ex = tk.Entry(row, width=5); ex.pack(side="left")
tk.Label(row, text="Y").pack(side="left")
ey = tk.Entry(row, width=5); ey.pack(side="left")
tk.Button(row, text="추가", command=add_typed).pack(side="left", padx=4)
ey.bind("<Return>", add_typed)
button(route_tab, "현재 위치 추가 (F8)", add_point)
pair = tk.Frame(route_tab); pair.pack(fill="x", padx=6, pady=1)
tk.Button(pair, text="선택 삭제", command=delete_point).pack(side="left", fill="x", expand=True)
tk.Button(pair, text="선택 해제", command=lambda: lst.selection_clear(0, tk.END)).pack(side="left", fill="x", expand=True)

for title, items in [("화면 영역", [("몹 찾을 영역 지정", lambda: pick_box("GAME_BOX")),
                                   ("X좌표 영역 지정", lambda: pick_box("X_BOX")),
                                   ("Y좌표 영역 지정", lambda: pick_box("Y_BOX"))]),
                     ("확인", [("좌표 읽기 확인", test_read), ("입력한 좌표로 숫자 배우기", learn_digits),
                              ("그림 인식 확인", check_match)])]:
    group = tk.LabelFrame(ready_tab, text=title); group.pack(fill="x", padx=6, pady=4)
    for text, cmd in items:
        button(group, text, cmd)

box = tk.Frame(set_tab); box.pack(padx=6, pady=6)
for i, (name, label, kind, low) in enumerate(SETTINGS):
    tk.Label(box, text=label).grid(row=i, column=0, sticky="w")
    entries[name] = tk.Entry(box, width=6)
    entries[name].insert(0, str(data["settings"].get(name, getattr(B, name))))
    entries[name].grid(row=i, column=1, padx=4, pady=1)
button(set_tab, "설정 적용", apply_settings)
tk.Checkbutton(set_tab, text="마지막 굴 뒤 처음부터 반복", variable=repeat).pack()
tk.Checkbutton(set_tab, text="힐/버프도 사용", variable=use_heal).pack()
button(set_tab, "굴 스킬 설정", skill_window)

saved = data.get("hunt2", [3, "right right", "left left left down down"])
min_monsters = tk.IntVar(value=saved[0])
reopen, leave = tk.StringVar(value=saved[1]), tk.StringVar(value=saved[2])
group = tk.LabelFrame(set_tab, text="빈 지역 찾기 (0명만 입장)"); group.pack(fill="x", padx=6, pady=4)
for i, (label, var) in enumerate([("시작할 최소 몹 수", min_monsters), ("선택 창 여는 키", reopen),
                                  ("마을로 나가는 키", leave)]):
    tk.Label(group, text=label).grid(row=i, column=0, sticky="w")
    tk.Entry(group, textvariable=var, width=18).grid(row=i, column=1, padx=4)

rev_tab = tk.Frame(tabs)
tabs.add(rev_tab, text="  부활  ")
tk.Checkbutton(rev_tab, text="사망하면 자동 부활 후 재사냥", variable=use_revive,
               command=save_revive).pack(pady=4)
grid = tk.Frame(rev_tab); grid.pack(padx=6)
for i, (key, label, _) in enumerate(R.FIELDS):
    tk.Label(grid, text=label).grid(row=i, column=0, sticky="w")
    tk.Entry(grid, textvariable=rev_vars[key], width=16).grid(row=i, column=1, padx=4, pady=1)
button(rev_tab, "부활 설정 저장", save_revive)
button(rev_tab, "체력바 영역 지정", lambda: pick_box("HP_BOX"))
button(rev_tab, "부활 순서 지금 시험", start_revive)

rest_tab = tk.Frame(tabs)
tabs.add(rest_tab, text="  휴식  ")
tk.Checkbutton(rest_tab, text="사냥할 곳이 없으면 쉬었다 다시", variable=use_rest,
               command=lambda: save_rest()).pack(pady=4)
grid = tk.Frame(rest_tab); grid.pack(padx=6)
for i, (label, var) in enumerate([("대기 시간(초)", rest_time), ("손목 끄기 키", rev_vars["wrist_off"]),
                                  ("손목 켜기 키", rev_vars["wrist"]), ("켠 뒤 탐색까지(초)", after_on),
                                  ("사냥 시작 때 누를 키", start_key),
                                  ("최대 연속 휴식 (0=무제한)", max_rest),
                                  ("최대 부활 (0=무제한)", max_revive)]):
    tk.Label(grid, text=label).grid(row=i, column=0, sticky="w")
    tk.Entry(grid, textvariable=var, width=10).grid(row=i, column=1, padx=4, pady=1)
button(rest_tab, "휴식 설정 저장", lambda: (save_revive(), save_rest()))
button(rest_tab, "기록 보기", open_log)
tk.Label(rest_tab, text="바꾼 뒤에는 빈 지역 찾기를 껐다 켜세요", fg="gray").pack()

run_row = tk.Frame(root); run_row.pack(fill="x", padx=8)
tk.Button(run_row, text="▶ 시작 (F9)", command=lambda: (reset_counts(), start(3)), bg="#2e7d32", fg="white",
          height=2).pack(side="left", fill="x", expand=True)
tk.Button(run_row, text="■ 정지 (F12)", command=halt, bg="#c62828", fg="white",
          height=2).pack(side="left", fill="x", expand=True)
hunt_button = tk.Button(root, text="빈 지역 찾기: OFF (F11)", bg="#9e9e9e", fg="white",
                        command=lambda: (reset_counts(), set_hunt(not hunt_on)))
hunt_button.pack(fill="x", padx=8, pady=(2, 0))
tk.Label(root, textvariable=status, wraplength=270, height=3).pack(pady=2)

keyboard.add_hotkey("f8", lambda: root.after(0, add_point))
keyboard.add_hotkey("f12", lambda: (stop.set(), hunt_stop.set(), rev_stop.set(), root.after(0, halt)))
keyboard.add_hotkey("f11", lambda: root.after(0, lambda: (reset_counts(), set_hunt(not hunt_on))))
keyboard.add_hotkey("f9", lambda: root.after(0, lambda: (reset_counts(), start())))
refresh()
threading.Thread(target=write_log, daemon=True).start()
show_state()
root.mainloop()
