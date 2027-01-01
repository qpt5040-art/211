"""도사 자동 이동 / 힐 / 줍기
설치: pip install mss opencv-python numpy pydirectinput keyboard pyautogui
준비: digits 폴더에 게임 좌표 숫자를 잘라 0.png ~ 9.png 로 저장
실행: python dosa_bot.py pos   (마우스 위치 확인)
      python dosa_bot.py test  (좌표 읽기만 확인, 키 입력 없음)
      python dosa_bot.py       (시작, F12 종료)
"""
import sys, time, glob, threading, os, base64
import cv2, numpy as np, mss, keyboard, pyautogui, pydirectinput

# ===== 내 게임에 맞게 수정 =====
X_BOX = {"left": 100, "top": 100, "width": 50, "height": 16}  # 좌표 X 영역
Y_BOX = {"left": 160, "top": 100, "width": 50, "height": 16}  # 좌표 Y 영역
HEAL_KEYS = ["1"]     # 힐 키
BUFF_KEYS = ["2"]     # 버프 키
PICKUP_KEY = ","      # 줍기 키
HEAL_EVERY, BUFF_EVERY, PICKUP_EVERY = 2.0, 120.0, 1.0  # 초

GAME_BOX = {"left": 0, "top": 0, "width": 800, "height": 600}  # 몹을 찾을 게임 화면
STOP_COUNT = 1        # 몹이 이 수 이상이면 멈춤 (많을 때만 멈추려면 3 등)
MATCH = 0.8           # 몹 인식 기준 (못 찾으면 낮추고, 헛것을 잡으면 높이기)
CLEAR_SECONDS = 1.0   # 몹이 이 시간 동안 안 보여야 다시 걸음

TILE = 24             # 화면에서 한 칸의 크기(픽셀). 내 게임에 맞게 수정
ITEM_RANGE = 8        # 이 칸 수 안의 아이템만 주우러 감

MON_RANGE = 5         # 내 주변 이 칸 수 안의 몹만 셈

# 굴마다 지나갈 좌표. 마지막 점은 다음 굴 입구
ROUTE = [
    [(10, 20), (10, 35), (25, 35)],  # 1굴 (예시)
    [(5, 8), (20, 8), (20, 30)],     # 2굴 (예시) ... 10굴까지 추가
]
# ==============================

DIGITS = {str(i): cv2.imread(f"digits/{i}.png", 0) for i in range(10)}

MONSTERS = [t for t in (cv2.imread(f, 0) for f in glob.glob("monsters/*.png")) if t is not None]

def load(folder):
    return [t for t in (cv2.imread(f, 0) for f in glob.glob(folder + "/*.png")) if t is not None]

ITEMS = load("items")
ME = load("me")   # 내 캐릭터 그림. 없으면 화면 중앙을 내 위치로 봄

def grab_game(sct):
    return cv2.cvtColor(np.array(sct.grab(GAME_BOX)), cv2.COLOR_BGRA2GRAY)

def find(img, templates):
    """찾은 그림들의 중심 픽셀 목록"""
    found = []
    for t in templates:
        h, w = t.shape
        res = cv2.matchTemplate(img, t, cv2.TM_CCOEFF_NORMED)
        for y, x in zip(*np.where(res >= MATCH)):
            c = (x + w // 2, y + h // 2)
            if all(abs(c[0] - fx) > w * 0.6 or abs(c[1] - fy) > h * 0.6 for fx, fy in found):
                found.append(c)
    return found

LOOP_FROM, LOOP_TO = 0, 8   # 반복할 굴 범위 (0 = 1굴, 8 = 9굴)

# ----- YOLO (model.onnx 가 있으면 그림 비교 대신 사용) -----
YOLO_CONF, YOLO_SIZE = 0.5, 640
NET, NAMES = None, []
if os.path.exists("model.onnx") and os.path.exists("model.txt"):
    NET = cv2.dnn.readNetFromONNX(np.fromfile("model.onnx", np.uint8))
    with open("model.txt", encoding="utf-8") as f:
        NAMES = f.read().split()

def detect(bgr):
    """{이름: [(x1, y1, x2, y2), ...]}"""
    h, w = bgr.shape[:2]
    r = YOLO_SIZE / max(h, w)
    canvas = np.full((YOLO_SIZE, YOLO_SIZE, 3), 114, np.uint8)
    small = cv2.resize(bgr, (round(w * r), round(h * r)))
    canvas[:small.shape[0], :small.shape[1]] = small
    NET.setInput(cv2.dnn.blobFromImage(canvas, 1 / 255, swapRB=True))
    out = NET.forward()[0].T                       # (후보 수, 4 + 종류 수)
    scores, ids = out[:, 4:].max(1), out[:, 4:].argmax(1)
    out, ids, scores = out[scores >= YOLO_CONF], ids[scores >= YOLO_CONF], scores[scores >= YOLO_CONF]
    boxes = [[(x - bw / 2) / r, (y - bh / 2) / r, bw / r, bh / r] for x, y, bw, bh in out[:, :4].tolist()]
    result = {n: [] for n in NAMES}
    if boxes:
        for i in np.array(cv2.dnn.NMSBoxes(boxes, scores.tolist(), YOLO_CONF, 0.45)).flatten():
            x, y, bw, bh = boxes[i]
            result[NAMES[ids[i]]].append((x, y, x + bw, y + bh))
    return result

ITEM_MATCH = 0.78             # 아이템 그림 인식 기준
MAP_W, MAP_H = 0.74, 0.78     # 영역(게임 화면 전체) 중 지도 부분. 소지품 목록은 제외

# ----- 내 캐릭터(흰 머리 도사) 찾기: 머리 그림 4방향과, 머리에서 발밑 칸까지의 거리 -----
HEADS = [(cv2.imdecode(np.frombuffer(base64.b64decode(d), np.uint8), 1), off) for d, off in [
    ("iVBORw0KGgoAAAANSUhEUgAAACcAAAAjCAIAAACYUIR0AAAHN0lEQVRYCY3BMYvs1hmA4Ve6FjtzNXPOwS42F5Jq0gUS3K0qwwSMm3RSkyIQ/wIt6v0b1LtNI8i/2EKG1Jkm1bIbrsEweGdGOtL9dDTJ/WBh1iwXP09UbTdhnkUCHwWiAIwSpjADbrV+E79B/ePfJz7p5jfJb1cx/xfJP/8zc8FexX/5/VsgzLNIiKrtJsyzSOCjQBSAH96fH0/8QtM0fFJd123bopqm4cLj42NVVTyLqu0mzLNI4KNAFIAf3p8fT/xC0zR8Ul3XbduimqbhwuPjY1VVPIuq7SbMs0jgo0AUgB/enx9P/ELTNHxSXddt26KapuHC4+NjVVU8i6rtJsyzSAB2+2m3D0BZllmW8ZJzjtcMCqjrum1bVNM0KOccEEI4Ho88i6rtJsyzSAB2+2m3D0BZllmW8ZJzjtcMCqjrum1bVNM0KOccEEI4Ho88i6rtJsyzSAB2+2m3D0BZllmW8ZJzjtcMCqjrum1bVNM0KOccEEI4Ho88i6rtJsyzSAB2+2m3D0BZllmWoZxzKGMMF0TEew8MCqjrum1bVNM0KOccF0Sk67qo2m7CPIsEYLefdvsAlGWZZRnKOYcyxnBBRLz3wKCAuq7btkU1TYNyznFBRLqui6rtZpzm4zABP07LH8MS+Pbbb7/88kuUMQZljOGCiHjvgUEBdV23bYtqmgblnEPFcQyISNd1UbXd3B+mu4cByPO8KAogTdMkSXjJGMMFEfHeA4MC6rpu2xbVNA3KOQfEcbxarQAR8d5H1XZzf5juHgYgz/OiKIA0TZMk4SVjDBdExHsPDAqo67ptW1TTNCjnHBDH8Wq1AkTEex9V2839Ybp7GIA8z4uiANI0TZKEl4wxXBAR7z0wKKCu67ZtUU3ToJxzQBzHq9UKEBHvfVRtN/eH6e5hAPI8L4oCSNM0SRLU27dvUcYYLkzT1Pc9MAzDOI7Abrf76aefUF999RXKWov67LPPABHx3kfVdnN/mO4eBiDP86IogDRNkyRBGWNQ1louiEjf98CogK7rRATlnEMZY7ggIt77qNpu7g/T3cMA5HleFAWQpmmSJChjDMpaywUR6fseGBXQdZ2IoJxzKGMMF0TEex/9/nfv/vDHP/31b38Hvvjii88//xxYLpdJkqCstajlcgmcz+cPHz4AItL3PTAqoOs6EUE551DGGCCO4zRNARHp+z66vr6+ubm5vb0FFgpYLpdJkqCstajFYgGcz+dxHAER6fseGBXQdZ2IoJxzKGMMEMfxer0GRKTv++j6+vrm5ub29hZYKGC5XCZJgrLWohaLBXA+n8dxBESk73tgVEDXdSKCcs6hjDFAHMfr9RoQkb7vo+vr65ubm9vbW2ChgOVymSQJylqLWiwWwPl8HscREJG+74FRAV3XiQjKOYcyxgBxHK/Xa0BE+r6Prq+vb25ubm9vgYUClstlkiQoay1qsVgA5/N5HEdARPq+B0YFdF0nIijnHMoYA8RxvF6vARHp+z66vr6+ubm5vb0FFgpYLpdJkqCstajFYgGcz+dxHAER6fseGBXQdZ2IoJxzKGMMEMfxer0GRKTv+6jabu4P093DAOR5XhQFkKZpkiQoYwzKWgtEUXR1dQWEEEQEGIZhHEfAey8iKGMMrxER731UbTf3h+nuYQDyPC+KAkjTNEkSlDEGZa0Foii6uroCQggiAgzDMI4j4L0XEZQxhteIiPc+qrab+8N09zAAeZ4XRQGkaZokCcoYg7LWAlEUXV1dASEEEQGGYRjHEfDeiwjKGMNrRMR7H1Xbzf1hunsYgDzPi6IA0jRNkgRljEFZa4Eoiq6uroAQgogAwzCM4wh470UEZYxBWWuBeZ6PxyMgIt77qNpu7g/T3cMA5HleFAWQpmmSJChjDMpaC0RRdHV1BYQQRAQYhmEcR8B7LyIoYwzKWgvM83w8HgER8d5H1Xbz3+P0r/cjsP36mz9//Q3w7t279XqNMsagrLVAFEWLxQKY51lEgA8fPozjCHjvRQRljEGlaQqEEE6nEyAi3vuo2m7CPIsEYLefdvsAlGWZZRnKOYcyxgBxHK/Xa17T972IoKy1qKenJ2Ce59PpBIhI13VRtd2EeRYJwG4/7fYBKMsyyzKUcw5ljAHiOF6v17ym73sRQVlrUU9PT8A8z6fTCRCRruuiarsJ8ywSgN1+2u0DUJZllmUo5xzKGAPEcbxer3lN3/cigrLWop6enoB5nk+nEyAiXddF1XYT5lkkALv9tNsHoCzLLMtQSZKgrLXAmzdvVqsVr5mm6Xw+o5IkQT09PQHzPB+PR2Ce5xBCVG03YZ5FArDbT7t9AMqyzLKMl5xzQBzHq9WKX+1wOAAhhOPxyLOo2m7CPIsEYLefdvsAlGWZZRkvOeeAOI5XqxW/2uFwAEIIx+ORZ1G13YR5FgnAbj/t9gFI0zRJEl76/vvvgTdv3qzXa361n3/+GXj//v13333Hs/8BYchlPtTgejsAAAAASUVORK5CYII=", (22, 115)),
    ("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", (12, 112)),
    ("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", (28, 112)),
    ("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", (20, 114)),
    ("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", (20, 115)),
    ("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", (28, 115)),
]]
HEAD_MATCH = 0.75
last_head = None     # 지난번에 찾은 위치 (그 주변부터 찾아서 빠르게)

def find_me(bgr):
    """도사가 서 있는 칸의 중심 픽셀. 못 찾으면 None"""
    global last_head
    part = bgr[:int(bgr.shape[0] * MAP_H), :int(bgr.shape[1] * MAP_W)]
    areas = [(0, 0, part)]
    if last_head:
        x0, y0 = max(last_head[0] - 150, 0), max(last_head[1] - 150, 0)
        areas.insert(0, (x0, y0, part[y0:y0 + 340, x0:x0 + 340]))
    for x0, y0, area in areas:
        best = (HEAD_MATCH, None, None)
        for t, (ox, oy) in HEADS:
            if t.shape[0] > area.shape[0] or t.shape[1] > area.shape[1]:
                continue
            _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(area, t, cv2.TM_CCOEFF_NORMED))
            if score >= best[0]:
                best = (score, (x0 + x, y0 + y), (x0 + x + ox, y0 + y + oy))
        if best[1]:
            last_head = best[1]
            return best[2]
    return None

AUTO_START = 0.0     # 완료 후 1굴에 다시 들어가면 이 초 뒤 자동 시작 (0 = 끔)
FIRST_CAVE = cv2.imdecode(np.frombuffer(base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAABsAAAAcCAAAAAC1upsxAAABcElEQVQoFV3BsYpTQRSA4f/sigdBWVw47BJu0ohYCAoWWgTWK6hMZb+VVuG29xF8hBSBIakdAymsrSy0Db7AliMLO7KdxciCTuAGbvJ9Yux7MD768VMhi7Hv5WQw/6yQBYy+4aPxqwMfKASMvtfnT4+jDxQCRt/43bPhlQ8UYuwaPnzx9tAHCjH26NnkxAcKMfbo2eTEBwoxFCIdg+TakQ8UYihEOgbJtSMfKMRQiHQMkmtHPlDIk9MD+MtG/v0ngtXNwAcKef/mDtywsf52GcHqZuADhXz8cBf+sfHl00UEq5uBDxTinh/BDdyC9fpaIbq2ms4BE9NjyKBwnVGIrq2mc8DEUMigkEEhuraazgETMHYk11azlUIWMHYk11azlUIWMHYk11azlUIWQyHTUzfVYplBxVDI9NRNtVhmUDEUMj11Uy2WGVSMvgT22N3/+p1CjL4Edm90+9cVhRh9CYwtMRIYHYXMlhgJjI5CZus/ok5sfvdTm3kAAAAASUVORK5CYII="), np.uint8), 0)   # 맵 이름 끝의 "-1"

def on_first_cave():
    """화면 위쪽 맵 이름이 1굴(-1)인지"""
    with mss.mss() as sct:
        m = sct.monitors[1]
        box = {"left": m["left"] + m["width"] * 30 // 100, "top": m["top"],
               "width": m["width"] * 25 // 100, "height": 60}
        gray = cv2.cvtColor(np.array(sct.grab(box)), cv2.COLOR_BGRA2GRAY)
    return cv2.matchTemplate(gray, FIRST_CAVE, cv2.TM_CCOEFF_NORMED).max() >= 0.9

def locate(sct):
    """(내 위치 또는 None, 몹 위치들, 흑백 화면)"""
    bgr = cv2.cvtColor(np.array(sct.grab(GAME_BOX)), cv2.COLOR_BGRA2BGR)
    global POS_AFTER
    POS_AFTER = read_pos(sct)          # 캡처 직후 좌표
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    me = find_me(bgr)
    if NET is None:
        return me, find(gray, MONSTERS), gray
    monsters = [((b[0] + b[2]) / 2, b[3] - TILE / 2) for b in detect(bgr).get("monster", [])]
    return me, monsters, gray

# 반투명 지붕 아래에 떨어진 모습 (코드에 내장, items 폴더 그림과 함께 사용)
ROOF_ITEM = cv2.imdecode(np.frombuffer(base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAACQAAAAkCAAAAADEa8dEAAADgElEQVQ4ESXBzWtUVxjA4d/7nnPvnbmTTDNJLDVRSxOiNV1McCkKhUrFvSBZSHddl0BXXbT/gF3M39IPkNhVRaiLFGyhUaSIJo3JfORjMnO/zjmdkOeRh4E0oltChGkxMTwhMhRAhHeIRR4G0ohuCRGm9a+HyoN+WAAR3iEW+QpqMd0KIqLWX5XiAV3wgAEHimwYAuQeatiLL0ioCiq3MGMgA4crkQ1DgNwfjWpo/VqUUFYU1d81gXTaOlyJfKcEqOgPDSprcYKvqMqtGLDz1uFLpFMhQsL744wwXosTjKUq/mRidDnJCQHpVIh/XeP64vikzGZsTGQpqjdMjN5lxZIEpFMh/nWN64vjkzKbsTGRpajeMDF6lxVLEpAfA4RduL4Yjl34QAWE4N8w4XfH4TM/RB6xg2lDI6FpOdcnDGBcMHJ0PZfkETuYNjQSmpZzfcIAxgUjR9dzSTrlDqYNjYSmRSBAnzCALGfk6HpWpFPuYNrQSGha5pQD6BMGnDnI6XpWpFPuYNrQSGha5pQD6BMGnDnI6XpWpBO9wrShkdC0zCkH0CcMOHOQ0/WsyPcaYdowGLKcUhPG0AeF3UNE2PfUZYNldA2297jR5FwfWvDiLXMR+55T2WAZXYPtPW40OdeHFrx4y1zEvudUNlhGUkgMU5aJafgdaUDpcIGLhufyjS65gHBhWgke0VbwvyIp1GwYOVk1/jf52i4PCxKZn67jjokbs+PxL7E2IIkPRz5ZDdUT+SE6Hpb1RFY+Sp/3Dz9vTD0Zj21kpmHxwuCP45qGfEq+jXqZS0WvLkTPeidf1tOfiyq1OqV8PD96ehgRyll5EO1bGrm/tlA97RV3k/gnoynasHwyz7MeeH9BHqgxspqF7b2yrtntOM5VN9F7VvKSrSPmcU4eqDGymoXtvbKu2e04zlU30XtW8pKtI+ZxTtYxmE89L/+jptwyLhc2Nb4r5CVbR3YOF8k6BrkCcUSqPM78HdjU+Ba83CVVk+JiWccgVyCOSJXHmb8Dmxrfgpe7pGpSXCz3KdDLkBhSw2bJF/AEvQmv3pMoNaWS+0wUMDtNTUkghwoKcI5egfcg95koYHaampJADhUU4By9Au9B1ksghpWLtGLqyikMCSPIK7aHNDRB1kvARNKskyhXDacwIrwD7+iV9UgTZL1kom4qz8RNyymM8f9wppAZNOF/T5uOwCJzYEgAAAAASUVORK5CYII="), np.uint8), 0)

def find_items(gray):
    part = gray[:int(gray.shape[0] * MAP_H), :int(gray.shape[1] * MAP_W)]
    found = []
    for t in ITEMS + [ROOF_ITEM]:
        h, w = t.shape
        res = cv2.matchTemplate(part, t, cv2.TM_CCOEFF_NORMED)
        for y, x in zip(*np.where(res >= ITEM_MATCH)):
            c = (x + w // 2, y + h // 2)
            if all(abs(c[0] - a) > w * 0.6 or abs(c[1] - b) > h * 0.6 for a, b in found):
                found.append(c)
    return found

def scan(sct):
    """(몹 수, 보이는 아이템의 게임 좌표)"""
    pos = read_pos(sct)
    me, monsters, gray = locate(sct)
    mx, my = me or (GAME_BOX["width"] // 2, GAME_BOX["height"] // 2)
    count = sum(max(abs(x - mx), abs(y - my)) <= (MON_RANGE + 0.5) * TILE for x, y in monsters)
    if pos is None or me is None:      # 내 위치를 모르면 줍기는 건너뜀
        return count, [], []
    tiles = [(pos[0] + round((x - mx) / TILE), pos[1] + round((y - my) / TILE))
             for x, y in find_items(gray)]
    if pos != POS_AFTER:               # 걷는 중: 위치는 부정확하지만 "보였다"는 알림
        return count, [], tiles
    return count, tiles, []

END_WAIT = 2.0       # 굴 끝(마지막 좌표 근처)에서 아이템을 확인하며 기다리는 시간 (0 = 끔)
ITEM_MEMORY = 60     # 한 번 본 아이템 위치를 기억하는 시간(초)
POS_AFTER = None

POINT_NOW = None     # 지금 향하는 좌표 번호 (창 표시용, 0부터)

SKILLS = []          # [굴, "키 순서", 입장 후 초, 반복 초, 키 간격, 누르는 시간, 횟수]
RECHECK_SECONDS = 2.0  # 몹 때문에 멈췄다가 출발한 뒤, 이 시간 동안은 다시 안 멈춤
ARRIVE = 3           # 마지막 좌표에서 이 칸 수 안이면 도착으로 봄
MAX_WAIT = 8.0       # 몹 때문에 이 시간 넘게 멈춰 있으면 이동 (0 = 끔)
ESCAPE_SECONDS = 3.0 # 그때 몹을 무시하고 걷는 시간

STOP = None          # 정지 신호 (창에서 누른 정지)
REPEAT_CAVES = False # True 면 마지막 굴 뒤에 첫 굴부터 다시
FINISHED = False

def stopped():
    return keyboard.is_pressed("f12") or bool(STOP and STOP.is_set())

def wait(seconds):
    end = time.time() + seconds
    while time.time() < end and not stopped():
        time.sleep(0.01)

def cast(keys, gap=0.15, hold_time=0.05, count=1):
    """q w e+r  : 차례로 누름, + 는 앞 키를 누른 채 뒤 키
    down:e ... up:e : 여러 키를 누르는 동안 계속 누름,  @0.5 : 0.5초 대기"""
    held = []
    try:
        for token in keys.split() * count:
            if stopped():
                break
            if token.startswith("@"):
                wait(float(token[1:]))
                continue
            if token.startswith("down:"):
                pydirectinput.keyDown(token[5:])
                held.append(token[5:])
            elif token.startswith("up:"):
                pydirectinput.keyUp(token[3:])
                if token[3:] in held:
                    held.remove(token[3:])
            else:
                parts = token.split("+")
                for k in parts:
                    pydirectinput.keyDown(k)
                    wait(0.03)
                wait(hold_time)
                for k in reversed(parts):
                    pydirectinput.keyUp(k)
            wait(gap)
    finally:
        for k in reversed(held):    # 눌린 채 남지 않게
            pydirectinput.keyUp(k)

DARK_LEVEL = 16      # 이 밝기보다 어두우면 검은 점
DARK_RATIO = 0.95    # 검은 점이 이 비율 이상이면 검은 화면

def is_black(gray):
    return float((gray < DARK_LEVEL).mean()) >= DARK_RATIO

class LoadingWatcher(threading.Thread):
    """굴을 넘어갈 때 나오는 검은 화면을 감시"""
    def __init__(self):
        super().__init__(daemon=True)
        self.done = threading.Event()
        self.seen_at = 0          # 마지막으로 검은 화면을 본 시각

    def run(self):
        # 몹 찾을 영역의 왼쪽 위~가운데만 봄 (오른쪽, 아래의 UI 는 제외)
        box = {"left": GAME_BOX["left"] + GAME_BOX["width"] // 10,
               "top": GAME_BOX["top"] + GAME_BOX["height"] // 10,
               "width": GAME_BOX["width"] * 55 // 100,
               "height": GAME_BOX["height"] * 55 // 100}
        with mss.mss() as sct:
            while not self.done.is_set():
                if is_black(cv2.cvtColor(np.array(sct.grab(box)), cv2.COLOR_BGRA2GRAY)):
                    self.seen_at = time.time()
                time.sleep(0.02)

class Scanner(threading.Thread):
    """몹/아이템 인식은 느려서 따로 돌림 (이동이 기다리지 않게)"""
    def __init__(self):
        super().__init__(daemon=True)
        self.done = threading.Event()
        self.ready = threading.Event()
        self.result = (0, [], [], 0)
        self.error = None

    def run(self):
        try:
            with mss.mss() as sct:
                while not self.done.is_set():
                    started = time.time()
                    self.result = (*scan(sct), started)
                    self.ready.set()
                    time.sleep(0.01)
        except Exception as e:
            self.error = e
            self.ready.set()

def read_number(sct, box):
    img = cv2.cvtColor(np.array(sct.grab(box)), cv2.COLOR_BGRA2GRAY)
    # 영역을 딱 맞게 잡아도 숫자 그림이 들어가도록 둘레를 넓힘
    img = cv2.copyMakeBorder(img, 4, 4, 4, 4, cv2.BORDER_REPLICATE)
    found = []
    for d, t in DIGITS.items():
        res = cv2.matchTemplate(img, t, cv2.TM_CCOEFF_NORMED)
        for y, x in zip(*np.where(res > 0.9)):
            found.append((res[y, x], x, d, t.shape[1]))
    picked = []
    for score, x, d, w in sorted(found, reverse=True):
        if all(abs(x - px) >= min(w, pw) * 0.7 for px, _, pw in picked):
            picked.append((x, d, w))
    return int("".join(d for _, d, _ in sorted(picked))) if picked else None

def read_pos(sct):
    x, y = read_number(sct, X_BOX), read_number(sct, Y_BOX)
    return None if x is None or y is None else (x, y)

pydirectinput.PAUSE = 0   # 기본으로 붙는 0.1초 대기 제거
MOVE_DELAY = 0.1          # 키를 톡 누른 뒤 쉬는 시간(초). 목표 근처에서 사용
SLOW_RANGE = 2            # 남은 거리가 이 칸 수 이하면 톡톡, 더 멀면 꾹 누름
STATE = ""   # 창에 보여줄 현재 상태

def tap(key):
    pydirectinput.keyDown(key)
    time.sleep(0.03)  # 게임이 입력을 알아챌 시간
    pydirectinput.keyUp(key)
    time.sleep(MOVE_DELAY)

START = 0             # 시작 굴 (0 = 1굴)
CAVE_NOW = None       # 지금 걷는 굴 (창 표시용)
START_DELAY = 0.0    # 시작 전 대기. 창의 시작 버튼을 눌렀을 때만 3초
STUCK_SECONDS = 8.0   # 이 시간 동안 목표에 가까워지지 않으면 막힌 것으로 봄

HELD = None       # 지금 꾹 누르고 있는 방향키
HELD_AT = 0

def hold(key):
    """방향키를 계속 누름. 키 반복이 필요한 게임을 위해 주기적으로 다시 보냄"""
    global HELD, HELD_AT
    if HELD != key:
        release()
    elif time.time() - HELD_AT < 0.03:
        return
    pydirectinput.keyDown(key)
    HELD, HELD_AT = key, time.time()

def release():
    global HELD
    if HELD:
        pydirectinput.keyUp(HELD)
        HELD = None

STEPS = {"up": (0, -1), "right": (1, 0), "down": (0, 1), "left": (-1, 0)}

def find_path(start, goal, walls, first=None):
    """막힌 칸(walls)을 피해 가는 방향키 목록. 길이 없으면 None"""
    order = sorted(STEPS, key=lambda k: (k != first, -((goal[0] - start[0]) * STEPS[k][0]
                                                    + (goal[1] - start[1]) * STEPS[k][1])))
    lo = [min(start[i], goal[i]) - 15 for i in (0, 1)]
    hi = [max(start[i], goal[i]) + 15 for i in (0, 1)]
    paths, queue = {start: []}, [start]
    for p in queue:
        if p == goal:
            return paths[p]
        for k in order:
            n = (p[0] + STEPS[k][0], p[1] + STEPS[k][1])
            if (n not in paths and (n == goal or n not in walls)
                    and all(lo[i] <= n[i] <= hi[i] for i in (0, 1))):
                paths[n] = paths[p] + [k]
                queue.append(n)
    return None

def dist(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def main(stop=None):
    scanner, watcher = Scanner(), LoadingWatcher()
    try:
        run(stop, scanner, watcher)
    finally:
        scanner.done.set()
        watcher.done.set()
        release()

def run(stop, scanner, watcher):
    global STOP, FINISHED
    STOP, FINISHED = stop, False
    global STATE, CAVE_NOW, POINT_NOW
    cave, point = START, 0
    moved_at = time.time()
    changed_at = 0                     # 마지막으로 굴이 바뀐 시각
    walls, wall_cave = {}, None        # 부딪혀서 알게 된 막힌 칸
    loading = False
    resync = False                     # 도착 전에 화면이 바뀜 → 위치를 다시 확인
    entered, due = None, {}            # 입장한 굴, 스킬별 다음 사용 시각
    stopped_at, escape_until = None, 0
    spots, spot_cave, last_scan = {}, None, 0   # 기억한 아이템: 좌표 -> [본 횟수, 마지막 시각]
    fired = {}                         # 좌표 스킬을 마지막으로 쓴 시각
    look_from, next_look = 0, 0        # 아이템을 언뜻 보고 멈춘 시각
    end_cave, end_until = None, 0      # 굴 끝에서 기다린 굴, 기다림이 끝나는 시각
    last = last_dir = goal = home = None
    heal_at = buff_at = seen_at = goal_until = 0
    ignore, failed = {}, {}
    best, best_at, watching = 999, time.time(), None
    time.sleep(START_DELAY)
    scanner.start()
    watcher.start()
    scanner.ready.wait()     # 첫 몹 확인이 끝나기 전에는 안 움직임
    best_at = time.time()
    with mss.mss() as sct:
        while not keyboard.is_pressed("f12") and not (stop and stop.is_set()):
            time.sleep(0.01)
            if scanner.error:
                raise scanner.error
            count, items, glimpsed, scanned_at = scanner.result
            now = time.time()
            # 검은 화면이 끝나면 다음 굴
            if now - watcher.seen_at < 0.8:
                release()
                loading = True
                STATE = f"{cave + 1}굴: 화면 전환 중"
                continue
            if loading:
                loading = False
                if now - changed_at > 5:      # 같은 전환을 두 번 세지 않음
                    path = ROUTE[cave] if cave < len(ROUTE) else []
                    # 마지막 좌표 근처에서 바뀐 경우에만 다음 굴
                    if path and last and dist(last, path[-1]) <= ARRIVE:
                        if cave >= LOOP_TO and not REPEAT_CAVES:
                            FINISHED = True
                            return          # 마지막 굴 끝 → 마을, 정지
                        cave = LOOP_FROM if cave >= LOOP_TO else cave + 1
                        point = 0
                        failed, ignore = {}, {}
                    else:
                        resync = True
                    changed_at = now
                last = last_dir = goal = home = watching = None
                moved_at = best_at = now
                continue
            CAVE_NOW = cave + 1
            if entered != cave:        # 새 굴에 들어옴
                entered, stopped_at, escape_until = cave, None, 0
                fired = {}
                due = {i: now + sk[2] for i, sk in enumerate(SKILLS)
                       if sk[0] == cave + 1 and (len(sk) < 9 or sk[7] < 0)}
            for i, t in list(due.items()):
                if now >= t:
                    _, keys, _, every = SKILLS[i][:4]
                    release()
                    cast(keys, *SKILLS[i][4:7])
                    if every > 0:
                        due[i] = time.time() + every
                    else:
                        del due[i]
            if cave >= len(ROUTE) or not ROUTE[cave]:
                STATE = f"{cave + 1}굴에 좌표가 없어요"
                release()
                time.sleep(0.3); best_at = now; continue
            path = ROUTE[cave]
            point = min(point, len(path) - 1)

            if now >= buff_at:
                release()
                for k in BUFF_KEYS: tap(k)
                buff_at = now + BUFF_EVERY
            if now >= heal_at and HEAL_KEYS:
                release()
                for k in HEAL_KEYS: tap(k)
                heal_at = now + HEAL_EVERY
            pos = read_pos(sct)
            for i, sk in enumerate(SKILLS):       # 좌표에 도착하면 쓰는 스킬
                if (pos and len(sk) >= 9 and sk[7] >= 0 and sk[0] == cave + 1
                        and dist(pos, (sk[7], sk[8])) <= 1
                        and (i not in fired or (sk[3] > 0 and now - fired[i] >= sk[3]))):
                    release()
                    wait(sk[2])
                    cast(sk[1], *sk[4:7])
                    fired[i] = moved_at = best_at = time.time()
            if resync and pos:
                resync = False
                prev = LOOP_TO if cave <= LOOP_FROM else cave - 1
                here = ROUTE[cave] if cave < len(ROUTE) else []
                back = ROUTE[prev] if prev < len(ROUTE) else []
                near = min((dist(pos, p) for p in here), default=999)
                # 이전 굴 입구 앞에 있으면 실수로 되돌아간 것
                if back and dist(pos, back[-1]) <= 4 and dist(pos, back[-1]) < near:
                    cave, here = prev, back
                if here:               # 가장 가까운 좌표부터 다시 끝까지
                    point = min(range(len(here)), key=lambda i: dist(pos, here[i]))
                failed = {}
                continue
            if count >= STOP_COUNT:
                seen_at = time.time()
            blocking = time.time() - seen_at < CLEAR_SECONDS and time.time() >= escape_until
            if not blocking:
                if stopped_at:         # 방금 정지가 풀림
                    escape_until = time.time() + RECHECK_SECONDS
                stopped_at = None
            else:
                stopped_at = stopped_at or time.time()
                if MAX_WAIT > 0 and time.time() - stopped_at > MAX_WAIT:
                    escape_until, stopped_at, blocking = time.time() + ESCAPE_SECONDS, None, False
            if blocking:
                STATE = f"{cave + 1}굴: 몹 때문에 정지 (좌표 {pos})"
                release()
                moved_at = best_at = time.time()
                continue
            if pos is None:
                STATE = "좌표를 못 읽어요 (X/Y 영역, 숫자 확인)"
                release()
                time.sleep(0.05); moved_at = best_at = time.time(); continue

            if spot_cave != cave:
                spots, spot_cave = {}, cave
            if scanned_at != last_scan:          # 본 아이템은 지나친 뒤에도 기억
                last_scan = scanned_at
                for p in items:
                    spots[p] = now
                new = [p for p in glimpsed if dist(p, pos) <= ITEM_RANGE
                       and not any(dist(p, q) <= 1 for q in list(spots) + list(ignore) if q == p
                                   or spots.get(q) or ignore.get(q, 0) >= now)]
                if new and goal is None and not look_from and now >= next_look:
                    look_from = now          # 잠깐 서서 정확한 위치를 확인
            spots = {p: t for p, t in spots.items() if now - t < ITEM_MEMORY}
            if look_from:
                if scanned_at < look_from + 0.1 and now - look_from < 2.0:
                    release()
                    STATE = f"{cave + 1}굴: 아이템 확인 중"
                    moved_at = best_at = now
                    continue
                look_from, next_look = 0, now + 2.0
            if goal is None:
                seen = [p for p in spots
                        if ignore.get(p, 0) < now and dist(p, pos) <= ITEM_RANGE]
                if seen:
                    goal = min(seen, key=lambda p: dist(p, pos))
                    goal_until = now + 6 + dist(goal, pos)     # 멀수록 오래 시도
                    home = home or pos
            if goal and (pos == goal or now > goal_until):
                release()
                if pos == goal:
                    tap(PICKUP_KEY)
                ignore[goal] = now + (600 if pos == goal else 30)   # 못 갔으면 곧 다시 시도
                spots.pop(goal, None)
                goal = None
                continue
            if goal is None and home and (pos == home or now > goal_until + 6):
                home = None

            # 다음 굴로 넘어가기 전에 잠깐 서서 바닥을 확인 (보이면 위에서 주우러 감)
            if (END_WAIT > 0 and ITEM_RANGE > 0 and goal is None and home is None
                    and point >= len(path) - 4 and dist(pos, path[-1]) <= ARRIVE):
                if end_cave != cave:
                    end_cave, end_until = cave, now + END_WAIT
                if now < end_until:
                    release()
                    STATE = f"{cave + 1}굴: 끝에서 아이템 확인 중"
                    moved_at = best_at = now
                    continue

            target = goal or home or path[point]
            POINT_NOW = point
            final = point == len(path) - 1 and not (goal or home)
            if pos == target and not (goal or home):
                if not final:
                    point += 1
                    continue
                release()
                if last_dir: tap(last_dir)   # 입구로 계속 진입
                last, best_at = pos, now
                continue

            # 막힘 감지: 1번째는 가장 가까운 좌표로, 2번째는 건너뜀
            if target != watching:
                watching, best, best_at = target, 999, now
            if dist(pos, target) < best:
                best, best_at = dist(pos, target), now
            elif now - best_at > STUCK_SECONDS:
                if goal or home:
                    if goal: ignore[goal] = now + 30
                    goal = home = None
                else:
                    failed[point] = failed.get(point, 0) + 1
                    # 앞 좌표로 건너뛰지 않도록 지금 순서 주변에서만 고름
                    others = [i for i in range(max(point - 3, 0), min(point + 1, len(path))) if i != point]
                    if failed[point] == 1 and others:
                        point = min(others, key=lambda i: dist(pos, path[i]))
                    else:
                        point = min(point + 1, len(path) - 1)
                watching = None
                continue

            if wall_cave != cave:
                walls, wall_cave, moved_at = {}, cave, now
            if pos != last:
                moved_at = now
            elif last_dir and now - moved_at > 0.6:    # 제자리면 앞 칸을 벽으로 기억
                step = STEPS[last_dir]
                walls[(pos[0] + step[0], pos[1] + step[1])] = now + 30   # 30초 뒤 잊음
                moved_at = now
                last_dir = None
            walls = {p: t for p, t in walls.items() if t > now}
            moves = find_path(pos, target, walls, last_dir)
            if moves is None:
                walls = {}
                moves = find_path(pos, target, walls, last_dir)
            if moves:
                key = moves[0]
                kind = "아이템" if goal else "복귀" if home else f"{point + 1}번 좌표"
                STATE = f"{cave + 1}굴: 현재 {pos} → {kind} {target}, 키 {key}, 기억한 아이템 {len(spots)}"
                run_length = next((i for i, k in enumerate(moves) if k != key), len(moves))
                if run_length > SLOW_RANGE:
                    hold(key)
                else:
                    release()
                    tap(key)
                last_dir = key
            last = pos
