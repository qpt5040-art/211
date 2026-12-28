"""도사 자동 이동 / 힐 / 줍기
설치: pip install mss opencv-python numpy pydirectinput keyboard pyautogui
준비: digits 폴더에 게임 좌표 숫자를 잘라 0.png ~ 9.png 로 저장
실행: python dosa_bot.py pos   (마우스 위치 확인)
      python dosa_bot.py test  (좌표 읽기만 확인, 키 입력 없음)
      python dosa_bot.py       (시작, F12 종료)
"""
import sys, time, glob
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

def find(sct, templates):
    """찾은 그림들의 중심 픽셀 목록"""
    img = cv2.cvtColor(np.array(sct.grab(GAME_BOX)), cv2.COLOR_BGRA2GRAY)
    found = []
    for t in templates:
        h, w = t.shape
        res = cv2.matchTemplate(img, t, cv2.TM_CCOEFF_NORMED)
        for y, x in zip(*np.where(res >= MATCH)):
            c = (x + w // 2, y + h // 2)
            if all(abs(c[0] - fx) > w * 0.6 or abs(c[1] - fy) > h * 0.6 for fx, fy in found):
                found.append(c)
    return found

def my_pixel(sct):
    me = find(sct, ME)
    return me[0] if me else (GAME_BOX["width"] // 2, GAME_BOX["height"] // 2)

def count_monsters(sct):
    mx, my = my_pixel(sct)
    return sum(max(abs(x - mx), abs(y - my)) <= (MON_RANGE + 0.5) * TILE
               for x, y in find(sct, MONSTERS))

def item_tiles(sct, pos):
    """보이는 아이템의 게임 좌표, 가까운 순"""
    mx, my = my_pixel(sct)
    tiles = [(pos[0] + round((x - mx) / TILE), pos[1] + round((y - my) / TILE))
             for x, y in find(sct, ITEMS)]
    dist = lambda p: abs(p[0] - pos[0]) + abs(p[1] - pos[1])
    return sorted((p for p in tiles if dist(p) <= ITEM_RANGE), key=dist)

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
MOVE_DELAY = 0.1          # 키를 누른 뒤 쉬는 시간(초)
STATE = ""   # 창에 보여줄 현재 상태

def tap(key):
    pydirectinput.keyDown(key)
    time.sleep(0.03)  # 게임이 입력을 알아챌 시간
    pydirectinput.keyUp(key)
    time.sleep(MOVE_DELAY)

def main(test=False, stop=None):
    global STATE
    missing = [k for k, v in DIGITS.items() if v is None]
    if missing:
        sys.exit(f"숫자 이미지가 없어요: {missing}")
    if not MONSTERS:
        sys.exit("monsters 폴더에 몹 이미지를 넣어 주세요")
    seen_at = 0
    last_dir = None
    cave = point = stuck = 0
    last = None
    heal_at = buff_at = 0
    goal = home = None   # 주우러 갈 칸, 돌아올 칸
    goal_until = 0
    ignore = {}          # 못 주운 칸은 잠시 무시
    time.sleep(3)  # 게임 창 클릭할 시간
    with mss.mss() as sct:
        while not keyboard.is_pressed("f12") and not (stop and stop.is_set()) and cave < len(ROUTE):
            pos = read_pos(sct)
            if test:
                print("좌표", pos, "몹", count_monsters(sct)); time.sleep(0.5); continue
            now = time.time()
            if now >= buff_at:
                for k in BUFF_KEYS: tap(k)
                buff_at = now + BUFF_EVERY
            if now >= heal_at:
                for k in HEAL_KEYS: tap(k)
                heal_at = now + HEAL_EVERY
            if count_monsters(sct) >= STOP_COUNT:
                seen_at = time.time()
            if time.time() - seen_at < CLEAR_SECONDS:  # 전투 중: 걷지 않음
                STATE = f"몹 때문에 정지 (좌표 {pos})"
                stuck = 0
                time.sleep(0.1); continue
            if pos is None:
                STATE = "좌표를 못 읽어요 (X/Y 영역, 숫자 확인)"
                time.sleep(0.1); continue

            # 마지막 점 근처에서 좌표가 크게 바뀌면 다음 굴로 이동한 것
            final = point == len(ROUTE[cave]) - 1
            if final and last and abs(pos[0]-last[0]) + abs(pos[1]-last[1]) > 3:
                cave, point, stuck, last = cave + 1, 0, 0, None
                time.sleep(1)
                continue

            # 아이템 줍기: 발견 -> 이동 -> 줍기 -> 원래 자리로 복귀
            if goal is None:
                seen = [p for p in item_tiles(sct, pos) if ignore.get(p, 0) < now]
                if seen:
                    goal, goal_until = seen[0], now + 6
                    home = home or pos
            if goal and (pos == goal or now > goal_until):
                if pos == goal:
                    tap(PICKUP_KEY)
                ignore[goal] = now + 10
                goal = None
                continue
            if goal is None and home and (pos == home or now > goal_until + 6):
                home = None

            tx, ty = goal or home or ROUTE[cave][point]
            final = final and not (goal or home)
            if pos == (tx, ty) and not final and not (goal or home):
                point += 1
                continue

            if final and pos == (tx, ty):  # 입구 앞: 들어오던 방향으로 계속 진입
                if last_dir: tap(last_dir)
                last = pos
                continue

            dx, dy = tx - pos[0], ty - pos[1]
            moves = []
            if dx: moves.append("right" if dx > 0 else "left")
            if dy: moves.append("down" if dy > 0 else "up")
            if abs(dy) > abs(dx): moves.reverse()

            stuck = stuck + 1 if pos == last else 0
            if stuck >= max(6, int(1.0 / MOVE_DELAY)):  # 벽이나 몹에 막히면 다른 방향 시도
                others = [d for d in ["up", "right", "down", "left"] if d not in moves[:1]]
                moves = [others[stuck % len(others)]]
            if moves:
                STATE = f"현재 {pos} → 목표 {(tx, ty)}, 키 {moves[0]}"
                tap(moves[0])
                last_dir = moves[0]
            last = pos

if __name__ == "__main__":
    if "pos" in sys.argv:
        while not keyboard.is_pressed("f12"):
            print(pyautogui.position()); time.sleep(0.5)
    else:
        main(test="test" in sys.argv)
