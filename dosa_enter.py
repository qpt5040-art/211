"""지역 선택 창에서 빈 지역을 골라 1굴에 들어가고, 몹이 있으면 매크로 시작"""
import base64, ctypes, time
import cv2, numpy as np, mss, pydirectinput
import dosa_bot as B

LAST = None           # 방금 사냥한 지역 (다음에는 건너뜀)
REST, REST_SECONDS, AFTER_ON = False, 300.0, 3.0   # 사냥할 곳이 없을 때 휴식
WRIST_OFF, WRIST_ON = "f6", "f5"
MAX_REST = 0          # 연속 휴식이 이 횟수를 넘으면 멈춤 (0 = 무제한)
START_KEYS = ""       # 몹을 확인해 사냥을 시작할 때 바로 누를 키
MAX_PEOPLE = 0        # 이 인원 이하인 지역만 입장
MIN_MONSTERS = 3      # 1굴에서 몹이 이 수 이상 보이면 사냥 시작
REOPEN_KEYS = "right right"   # 마을에서 지역 선택 창을 여는 키
EXIT_KEYS = "left left left down down"   # 1굴에서 마을로 나가는 키

def _png(d):
    return cv2.imdecode(np.frombuffer(base64.b64decode(d), np.uint8), 0)

HEAD = _png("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")
DIGITS = {
    0: _png("iVBORw0KGgoAAAANSUhEUgAAAAwAAAAUCAAAAACcm4PNAAAALklEQVQYGUXBsQEAAACCIP3/aBsD44wzzjjjjDPOOOOMM84444wzzjjjjDPOuAGXrhQB3VCFlgAAAABJRU5ErkJggg=="),
    1: _png("iVBORw0KGgoAAAANSUhEUgAAAAwAAAAUCAAAAACcm4PNAAAAX0lEQVQYGS3BsRHCQBAEwVkXGWeQ05vImvhJhb1C3WGpVN7U/bmpfLleF3+Bc87MUGGpVFgqFZZKhaVSYalUWCoVlkqFpVJhqVRYKhWWSoWlUmHNzDmH8FAJD5XwUPkBHTsUAWvzmpgAAAAASUVORK5CYII="),
    2: _png("iVBORw0KGgoAAAANSUhEUgAAAAwAAAAUCAAAAACcm4PNAAAAhUlEQVQYGU3BIQ4CMRRF0fsUCQqBxIJmCe1KCIIV1JOAZwUI/Ch20CY4FB45KBSKBPXJ5HcGzhEcNnSOCS0eb9x4JosFF7IsFlzIslhwISs1LS5kMQhZDCZLUW3ZI6oRH0Rnel1dAPFHMOeOE6w54ZSalp4sFnqyWOjJbrszlYzni0rGzxeqqCROAah89AAAAABJRU5ErkJggg=="),
    3: _png("iVBORw0KGgoAAAANSUhEUgAAAAwAAAAUCAAAAACcm4PNAAAAMUlEQVQYGU3BQQHAQBCEMDBfNedx+xwSj/EYj/EYHyMhISEhISEhISEh4cd4jMd4zA+2pwhAzyARvQAAAABJRU5ErkJggg=="),
    4: _png("iVBORw0KGgoAAAANSUhEUgAAAAwAAAAUCAAAAACcm4PNAAAAn0lEQVQYGS3BIU4DQRQA0PeDIKlfNMneAb/ZgxBk82XFXgBTh5mtJEEguUGTVZygVU0PQhBDhu574Wbz9ptCc/f4+TSn0HTnzpxC0507cwpNd3owp9Bsnnf9nIIX74zTJQVFokhBkShScO8HRYo6LJoiRR0WTZGiDoumSFFfPy4YJ/tjVF/f2Pauh9j5t+1dD+FmnOyPYVWksCpSWBXpD75gLvulzjJ1AAAAAElFTkSuQmCC"),
    5: _png("iVBORw0KGgoAAAANSUhEUgAAAAwAAAAUCAAAAACcm4PNAAAAoUlEQVQYGTXBKwoCYRiG0eddg91LMRiFf8A1GNyB4CIMIsIswCQorkPEokUEwz8wwTJGFaPBSRbhc5zLOarFdQqPrgySNwUZ2+mFgowgoiQjiCjJCCJKMoKIkozB/kNBBjMPvGKQkUsWa5AxvwPXQ2MUyoablD93PKn5/JJzHlFxHlFxHlFxHk1WKTnnkbVu5NxurF687JA5h+1Y4B2ZXR9+UMc2AqPXHNgAAAAASUVORK5CYII="),
}

def grab(sct):
    return cv2.cvtColor(np.array(sct.grab(sct.monitors[1])), cv2.COLOR_BGRA2GRAY)

def find_window(gray):
    """지역 선택 창 제목의 왼쪽 위. 없으면 None"""
    _, score, _, loc = cv2.minMaxLoc(cv2.matchTemplate(gray, HEAD, cv2.TM_CCOEFF_NORMED))
    return loc if score >= 0.8 else None

def people(gray, x, y, n):
    """n번째(0부터) 지역의 인원. 못 읽거나 두 자리면 99"""
    cy = y + 117 + 54 * n
    m = (gray[cy - 16:cy + 16, x + 465:x + 524] > 165).astype(np.uint8) * 255
    cols = np.flatnonzero(m.any(0))
    if not len(cols) or cols[-1] - cols[0] > 46:
        return 99
    end = cols[0]
    while end + 1 in cols:
        end += 1
    d = m[:, cols[0]:end + 1]
    rows = np.flatnonzero(d.any(1))
    d = cv2.resize(d[rows[0]:rows[-1] + 1], (12, 20)).astype(int)
    diff, num = min((np.abs(d - t).mean(), k) for k, t in DIGITS.items())
    return num if diff < 40 else 99

def click(x, y):
    try:
        ctypes.windll.user32.SetCursorPos(int(x), int(y))
    except AttributeError:
        pydirectinput.moveTo(int(x), int(y))
    time.sleep(0.15)
    pydirectinput.mouseDown()
    time.sleep(0.05)
    pydirectinput.mouseUp()
    time.sleep(0.3)

def selected_row(gray, x, y):
    """밝게 표시된(선택된) 지역 번호(0부터). 없으면 None"""
    light = [gray[y + 117 + 54 * n - 16:y + 117 + 54 * n + 16, x + 60:x + 420].mean() for n in range(5)]
    n = int(np.argmax(light))
    return n if light[n] - sorted(light)[2] > 25 else None

def press(keys):
    B.cast(keys, 0.3, 0.08)

def choose(sct, n):
    """방향키로 n번째 지역을 고르고 엔터"""
    for _ in range(8):
        if B.stopped():
            return False
        gray = grab(sct)
        win = find_window(gray)
        if not win:
            return False
        cur = selected_row(gray, *win)
        if cur == n:
            if people(gray, *win, n) > MAX_PEOPLE:   # 그사이 누가 들어갔으면 취소
                return False
            press("enter")
            return True
        press("down" if cur is None or cur < n else "up")
    return False

def monsters_seen(sct):
    """지도에 보이는 몹 수 (세 번 확인해 가장 큰 값)"""
    best = 0
    for _ in range(3):
        bgr = cv2.cvtColor(np.array(sct.grab(B.GAME_BOX)), cv2.COLOR_BGRA2BGR)
        h, w = bgr.shape[:2]
        found = B.detect(bgr).get("monster", [])
        best = max(best, sum(b[0] < w * B.MAP_W and b[1] < h * B.MAP_H for b in found))
        if best >= MIN_MONSTERS:   # 충분히 보이면 바로 끝냄
            break
        B.wait(0.4)
    return best

def wait_for(check, seconds):
    end = time.time() + seconds
    while time.time() < end and not B.stopped():
        if check():
            return True
        time.sleep(0.2)
    return False

def run(stop):
    """몹이 있는 1굴을 찾으면 True"""
    global LAST
    B.STOP = stop
    tried, misses, rests = set(), 0, 0
    time.sleep(3)
    with mss.mss() as sct:
        while not B.stopped():
            gray = grab(sct)
            win = find_window(gray)
            if not win:
                if B.on_first_cave():
                    B.STATE = "마을에서 시작해 주세요"
                    return False
                misses += 1
                if misses > 6:
                    B.STATE = "지역 선택 창이 안 떠서 멈춥니다"
                    return False
                if misses % 3 == 0:          # 안 열리면 한 걸음 물러났다가
                    press("left")
                press(REOPEN_KEYS)
                B.wait(1.5)
                continue
            misses = 0
            counts = [people(gray, *win, n) for n in range(5)]
            start = 0 if LAST is None else LAST + 1      # 방금 간 지역 다음부터
            free = [n for n in ((start + i) % 5 for i in range(5))
                    if counts[n] <= MAX_PEOPLE and n not in tried and n != LAST]
            if not free:
                tried.clear()
                click(win[0] + 455, win[1] + 772)      # QUIT
                if not REST:
                    B.STATE = f"사냥할 지역 없음 {counts}, 10초 뒤 다시 확인"
                    B.wait(10)
                    continue
                B.cast(WRIST_OFF, 0.3, 0.3)
                if MAX_REST and rests >= MAX_REST:
                    B.STATE = f"{rests}번 쉬어도 사냥할 곳이 없어 멈춥니다"
                    return False
                rests += 1
                end = time.time() + REST_SECONDS
                while time.time() < end and not B.stopped():
                    B.STATE = f"휴식 중, {int(end - time.time())}초 남음 (F12 취소)"
                    B.wait(1)
                if B.stopped():
                    break
                B.cast(WRIST_ON, 0.3, 0.3)
                B.wait(AFTER_ON)
                LAST = None          # 쉬었으니 모든 지역을 다시 확인
                continue
            n = free[0]
            B.STATE = f"{n + 1}지역 선택"
            if not choose(sct, n):
                B.wait(0.5)
                continue
            tried.add(n)
            if not wait_for(B.on_first_cave, 15):
                B.STATE = "1굴 입장을 확인하지 못했어요"
                continue
            B.wait(0.3)
            seen = monsters_seen(sct)
            if B.stopped():
                break
            if seen >= MIN_MONSTERS:
                B.STATE = f"{n + 1}지역 몹 {seen}마리, 사냥 시작"
                if START_KEYS:
                    B.cast(START_KEYS, 0.2, 0.3)
                LAST = n
                return True
            B.STATE = f"{n + 1}지역 몹 {seen}마리, 나갑니다"
            press(EXIT_KEYS)
            if not wait_for(lambda: not B.on_first_cave(), 8):
                B.STATE = "1굴에서 나가지 못해 멈춥니다"
                return False
            B.wait(2)
    return False
