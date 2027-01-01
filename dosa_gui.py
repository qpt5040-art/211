"""좌표 찍기 + 시작/정지 창. 실행: python dosa_gui.py (dosa_bot.py와 같은 폴더)"""
import ctypes, glob, json, os, sys, threading, time
import tkinter as tk
from tkinter import messagebox
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)  # 화면 배율에 의한 좌표 어긋남 방지
except Exception:
    pass
import mss, keyboard, cv2, numpy as np

# exe면 exe가 있는 폴더, 아니면 이 파일의 폴더 (이미지를 읽기 전에 이동)
os.chdir(os.path.dirname(os.path.abspath(sys.executable if getattr(sys, "frozen", False) else __file__)))
import dosa_bot as B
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
status = tk.StringVar(value="F8: 현재 위치 추가 / F12: 정지")
use_heal = tk.BooleanVar(value=False)

def save():
    with open(SAVE, "w", encoding="utf-8") as f:
        json.dump(data, f)

def refresh():
    lst.delete(0, tk.END)
    for i, (x, y) in enumerate(data["route"][cave.get() - 1], 1):
        lst.insert(tk.END, f"{i}. ({x}, {y})")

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
    data["route"][cave.get() - 1].append(list(pos))
    save(); refresh()
    status.set(f"{cave.get()}굴에 {pos} 추가")

def typed():
    try:
        return int(ex.get()), int(ey.get())
    except ValueError:
        status.set("X, Y에 숫자를 입력하세요")

def add_typed(event=None):
    pos = typed()
    if pos:
        data["route"][cave.get() - 1].append(list(pos))
        save(); refresh()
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
    sel = lst.curselection()
    if sel:
        del data["route"][cave.get() - 1][sel[0]]
        save(); refresh()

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
            ("ITEM_RANGE", "아이템 줍기 범위(칸)", int, 0),
            ("CLEAR_SECONDS", "몹 사라진 뒤 대기(초)", float, 0),
            ("MATCH", "그림 인식 기준(0.5~1)", float, 0.5),
            ("TILE", "한 칸 크기(픽셀)", int, 8),
            ("PICKUP_KEY", "줍기 키", str, ""),
            ("MOVE_DELAY", "이동 간격(초, 작을수록 빠름)", float, 0.02),
            ("ENTER_KEY", "굴 입장 때 누를 키", str, ""),
            ("ENTER_COUNT", "입장 키 횟수", int, 0)]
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

def learn_cave():
    """지금 선택한 굴 번호와 맵 이름의 끝 숫자를 짝지어 저장"""
    apply_boxes()
    if not B.CAVE_BOX:
        return status.set("'굴 숫자 영역 지정'을 먼저 하세요")
    with mss.mss() as sct:
        img = cv2.cvtColor(np.array(sct.grab(B.CAVE_BOX)), cv2.COLOR_BGRA2GRAY)
    mask = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    x, y, w, h = cv2.boundingRect(mask)
    cut = img[max(y - 1, 0):y + h + 1, max(x - 1, 0):x + w + 1]
    os.makedirs("caves", exist_ok=True)
    cv2.imwrite(f"caves/{cave.get()}.png", cut)
    B.CAVES[cave.get()] = cut
    status.set(f"배운 굴 번호: {sorted(B.CAVES)}")

watch_on = threading.Event()

def watch_cave1(count):
    """1굴에 새로 들어온 순간에만 F5 (이동과 별개로 동작)"""
    armed, away_since = False, None
    with mss.mss() as sct:
        while watch_on.is_set():
            apply_boxes()
            if B.read_cave(sct) == 1:
                if armed:
                    time.sleep(0.5)   # 화면이 다 뜰 시간
                    for _ in range(count):
                        B.tap("f5")   # 이동 키와 같은 방식
                        time.sleep(0.3)
                armed, away_since = False, None
            else:
                away_since = away_since or time.time()
                if time.time() - away_since > 1.5:
                    armed = True
            time.sleep(0.2)

def toggle_watch():
    if not use_watch.get():
        return watch_on.clear()
    if 1 not in B.CAVES or "CAVE_BOX" not in data["boxes"]:
        use_watch.set(False)
        return status.set("먼저 1굴 숫자를 배우세요")
    watch_on.set()
    threading.Thread(target=watch_cave1, args=(f5_count.get(),), daemon=True).start()
    status.set("1굴 입장 감시 중")

def run_bot():
    try:
        B.main(stop=stop)
        B.STATE = "종료됨 (정지했거나 경로 끝)"
    except BaseException as e:
        B.STATE = f"오류: {e!r}"

def show_state():
    if worker and worker.is_alive() and B.CAVE_NOW and B.CAVE_NOW != cave.get() and B.CAVE_NOW <= 10:
        cave.set(B.CAVE_NOW)
        refresh()
    if B.STATE:
        status.set(B.STATE)
        if not (worker and worker.is_alive()):
            B.STATE = ""
    root.after(300, show_state)

def start():
    global worker
    if not apply_settings():
        return
    if worker and worker.is_alive():
        return
    route = [[tuple(p) for p in pts] for pts in data["route"]]
    if not route[cave.get() - 1]:
        return messagebox.showinfo("알림", "선택한 굴에 좌표가 없어요")
    if not B.MONSTERS or any(v is None for v in B.DIGITS.values()):
        return messagebox.showinfo("알림", "monsters, digits 폴더 이미지를 확인하세요")
    apply_boxes()
    B.ROUTE = route
    B.START = cave.get() - 1
    B.CAVE_NOW = None
    if not hasattr(start, "keys"):
        start.keys = (B.HEAL_KEYS, B.BUFF_KEYS)
    B.HEAL_KEYS, B.BUFF_KEYS = start.keys if use_heal.get() else ([], [])
    stop.clear()
    B.STATE = "3초 안에 게임 창을 클릭하세요"
    worker = threading.Thread(target=run_bot, daemon=True)
    worker.start()

top_row = tk.Frame(root); top_row.pack(padx=8, pady=4)
tk.Label(top_row, text="굴 번호").pack(side="left")
tk.Spinbox(top_row, from_=1, to=10, width=4, textvariable=cave, command=refresh,
           state="readonly").pack(side="left")
lst = tk.Listbox(root, width=36, height=12); lst.pack(padx=8)
row = tk.Frame(root); row.pack(pady=4)
tk.Label(row, text="X").pack(side="left")
ex = tk.Entry(row, width=6); ex.pack(side="left")
tk.Label(row, text="Y").pack(side="left")
ey = tk.Entry(row, width=6); ey.pack(side="left")
tk.Button(row, text="직접 추가", command=add_typed).pack(side="left", padx=4)
ey.bind("<Return>", add_typed)
tk.Button(root, text="입력한 좌표로 숫자 배우기", command=learn_digits).pack(fill="x", padx=8)
for text, cmd in [("굴 숫자 영역 지정", lambda: pick_box("CAVE_BOX")), ("이 굴 번호 배우기", learn_cave), ("인식 확인", check_match), ("좌표 읽기 확인", test_read), ("현재 위치 추가 (F8)", add_point), ("선택한 좌표 삭제", delete_point),
                  ("X좌표 영역 지정", lambda: pick_box("X_BOX")),
                  ("Y좌표 영역 지정", lambda: pick_box("Y_BOX")),
                  ("몹 찾을 영역 지정", lambda: pick_box("GAME_BOX"))]:
    tk.Button(root, text=text, command=cmd).pack(fill="x", padx=8)
box = tk.LabelFrame(root, text="설정"); box.pack(fill="x", padx=8, pady=4)
for i, (name, label, kind, low) in enumerate(SETTINGS):
    tk.Label(box, text=label).grid(row=i, column=0, sticky="w")
    entries[name] = tk.Entry(box, width=6)
    entries[name].insert(0, str(data["settings"].get(name, getattr(B, name))))
    entries[name].grid(row=i, column=1, padx=4)
tk.Button(box, text="설정 적용", command=apply_settings).grid(row=len(SETTINGS), column=0, columnspan=2, sticky="we")
use_watch = tk.BooleanVar(value=False)
f5_count = tk.IntVar(value=2)
f5_row = tk.Frame(root); f5_row.pack()
tk.Checkbutton(f5_row, text="1굴 입장 시 F5", variable=use_watch, command=toggle_watch).pack(side="left")
tk.Spinbox(f5_row, from_=2, to=3, width=3, textvariable=f5_count, state="readonly").pack(side="left")
tk.Label(f5_row, text="번").pack(side="left")
tk.Checkbutton(root, text="힐/버프도 사용", variable=use_heal).pack()
tk.Button(root, text="선택한 굴부터 시작 (F9)", command=start).pack(fill="x", padx=8)
tk.Button(root, text="정지 (F12)", command=stop.set).pack(fill="x", padx=8)
tk.Label(root, textvariable=status, wraplength=260).pack(pady=4)

keyboard.add_hotkey("f8", lambda: root.after(0, add_point))
keyboard.add_hotkey("f12", stop.set)
keyboard.add_hotkey("f9", lambda: root.after(0, start))
refresh()
show_state()
root.mainloop()
