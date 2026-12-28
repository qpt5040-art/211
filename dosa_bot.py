"""도사 자동 이동 / 힐 / 줍기
설치: pip install mss opencv-python numpy pydirectinput keyboard pyautogui
준비: digits 폴더에 게임 좌표 숫자를 잘라 0.png ~ 9.png 로 저장
실행: python dosa_bot.py pos   (마우스 위치 확인)
      python dosa_bot.py test  (좌표 읽기만 확인, 키 입력 없음)
      python dosa_bot.py       (시작, F12 종료)
"""
import sys, time, glob, threading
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

def scan(sct):
    """한 번 캡처해서 (몹 수, 보이는 아이템의 게임 좌표)를 돌려줌"""
    pos = read_pos(sct)
    img = grab_game(sct)
    me = find(img, ME)
    mx, my = me[0] if me else (GAME_BOX["width"] // 2, GAME_BOX["height"] // 2)
    count = sum(max(abs(x - mx), abs(y - my)) <= (MON_RANGE + 0.5) * TILE
                for x, y in find(img, MONSTERS))
    tiles = [] if pos is None else [
        (pos[0] + round((x - mx) / TILE), pos[1] + round((y - my) / TILE))
        for x, y in find(img, ITEMS)]
    return count, tiles

LOADING = cv2.imread("loading.png", 0)   # "Loading map..." 글자 그림
LOADING_MATCH = 0.7

class LoadingWatcher(threading.Thread):
    """화면 전체에서 로딩 글자를 찾음. 크기가 달라도 찾도록 여러 배율로 비교"""
    def __init__(self):
        super().__init__(daemon=True)
        self.done = threading.Event()
        self.seen_at = 0          # 마지막으로 로딩화면을 본 시각
        self.scales = [s / 20 for s in range(5, 26)]   # 0.25 ~ 1.25배

    def match(self, gray):
        small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        for s in self.scales:
            t = cv2.resize(LOADING, None, fx=s / 2, fy=s / 2, interpolation=cv2.INTER_AREA)
            if t.shape[0] > small.shape[0] or t.shape[1] > small.shape[1]:
                continue
            if cv2.matchTemplate(small, t, cv2.TM_CCOEFF_NORMED).max() >= LOADING_MATCH:
                self.scales = [s]   # 한 번 찾으면 그 배율만 사용 (빨라짐)
                return True
        return False

    def run(self):
        if LOADING is None:
            return
        with mss.mss() as sct:
            while not self.done.is_set():
                if self.match(cv2.cvtColor(np.array(sct.grab(sct.monitors[1])), cv2.COLOR_BGRA2GRAY)):
                    self.seen_at = time.time()
                time.sleep(0.05)

class Scanner(threading.Thread):
    """몹/아이템 인식은 느려서 따로 돌림 (이동이 기다리지 않게)"""
    def __init__(self):
        super().__init__(daemon=True)
        self.done = threading.Event()
        self.ready = threading.Event()
        self.result = (0, [])
        self.error = None

    def run(self):
        try:
            with mss.mss() as sct:
                while not self.done.is_set():
                    self.result = scan(sct)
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
    global STATE, CAVE_NOW
    cave, point = START, 0
    moved_at = time.time()
    changed_at = 0                     # 마지막으로 굴이 바뀐 시각
    walls, wall_cave = {}, None        # 부딪혀서 알게 된 막힌 칸
    loading = False
    last = last_dir = goal = home = None
    heal_at = buff_at = seen_at = goal_until = 0
    ignore, failed = {}, {}
    best, best_at, watching = 999, time.time(), None
    time.sleep(3)
    scanner.start()
    watcher.start()
    scanner.ready.wait()     # 첫 몹 확인이 끝나기 전에는 안 움직임
    best_at = time.time()
    with mss.mss() as sct:
        while not keyboard.is_pressed("f12") and not (stop and stop.is_set()):
            time.sleep(0.01)
            if scanner.error:
                raise scanner.error
            count, items = scanner.result
            now = time.time()
            # 로딩화면이 끝나면 다음 굴
            if now - watcher.seen_at < 0.8:
                release()
                loading = True
                STATE = f"{cave + 1}굴: 로딩 중"
                continue
            if loading:
                loading = False
                if now - changed_at > 5:      # 같은 로딩을 두 번 세지 않음
                    cave, point, changed_at = cave + 1, 0, now
                    failed, ignore = {}, {}
                last = last_dir = goal = home = watching = None
                moved_at = best_at = now
                continue
            CAVE_NOW = cave + 1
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
            if count >= STOP_COUNT:
                seen_at = time.time()
            if time.time() - seen_at < CLEAR_SECONDS:
                STATE = f"{cave + 1}굴: 몹 때문에 정지 (좌표 {pos})"
                release()
                moved_at = best_at = time.time()
                continue
            if pos is None:
                STATE = "좌표를 못 읽어요 (X/Y 영역, 숫자 확인)"
                release()
                time.sleep(0.05); moved_at = best_at = time.time(); continue

            if goal is None:
                seen = sorted((p for p in items
                               if ignore.get(p, 0) < now and dist(p, pos) <= ITEM_RANGE),
                              key=lambda p: dist(p, pos))
                if seen:
                    goal, goal_until = seen[0], now + 6
                    home = home or pos
            if goal and (pos == goal or now > goal_until):
                release()
                if pos == goal:
                    tap(PICKUP_KEY)
                ignore[goal] = now + 10
                goal = None
                continue
            if goal is None and home and (pos == home or now > goal_until + 6):
                home = None

            target = goal or home or path[point]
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
                    others = [i for i in range(len(path)) if i != point]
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
                STATE = f"{cave + 1}굴: 현재 {pos} → {kind} {target}, 키 {key}"
                run_length = next((i for i, k in enumerate(moves) if k != key), len(moves))
                if run_length > SLOW_RANGE:
                    hold(key)
                else:
                    release()
                    tap(key)
                last_dir = key
            last = pos
