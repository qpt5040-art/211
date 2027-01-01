"""죽으면 부활 → 동행자 소환 → 대상 고정 → 마을 입구로 이동"""
import base64, time
import cv2, numpy as np, mss
import dosa_bot as B
import dosa_enter as E

# 이름, 설명, 기본값 (창의 '부활' 탭에서 바꿈)
FIELDS = [("wrist_off", "손목 매크로 끄기 키", "f6"),
          ("wrist", "손목 매크로 켜기 키", "f5"),
          ("move", "비영사천문 이동", "1 @0.5 1 enter"),
          ("revive", "부활", "f enter"),
          ("party", "동행자 창", "f1"),
          ("summon", "선택 후 소환", "enter @0.8 enter"),
          ("close", "창 닫기", "esc"),
          ("goal", "부활 후 갈 좌표 X Y", "148 73"),
          ("gap", "단계 사이 대기(초)", "1.5")]
CFG = {k: d for k, _, d in FIELDS}
HP_BOX = None         # 체력바 영역. None 이면 화면 비율로 잡음

def _png(d):
    return cv2.imdecode(np.frombuffer(base64.b64decode(d), np.uint8), 0)

TITLE = _png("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")
WAITING = _png("iVBORw0KGgoAAAANSUhEUgAAADwAAAAeCAAAAABV8yKTAAABDElEQVQ4EaXBQY7jMBDAQPL/j+a25AibieGTq+QFeUFekBdki4sQMkIu8UVGyCJbyEfICLkJGSGLbCEfISPkJmSELLIlR8gIuQkZIYtsyREyQm5CRsgiW3KEjJCbkBGyyJYcISPkJmSELLIlR8gIuQkZIYtsyREyQm5CRsgiW3KEjJCbkBGyyJYcISPkScgiW3LEh/xILiGLbMkRH/IjZAtZZEuOkBHyI2QLWWRLjpAR8iO5hCyyJUfICHkSssiWHCEj5I/kCFlkS46QEfIkZJEtOUJGyJfkv5BFtpCPkBHyJGSRLS5CyAi5BMi3kEW2uAghI+QSyB8hi/wKGSFPQhb5FTJCnoQs8oK88A84X24fTHdMigAAAABJRU5ErkJggg==")     # 상태 글자 "대기"

def is_dead(sct):
    """체력바에 빨간색이 거의 없으면 사망"""
    m = sct.monitors[1]
    box = HP_BOX or {"left": m["left"] + int(m["width"] * 0.881), "top": m["top"] + int(m["height"] * 0.843),
                     "width": int(m["width"] * 0.101), "height": int(m["height"] * 0.020)}
    img = np.array(sct.grab(box))[:, :, :3].astype(int)
    blue, green, red = img[..., 0], img[..., 1], img[..., 2]
    return ((red > 150) & (green < 110) & (blue < 90)).mean() < 0.005

def red_target(sct):
    """대상 고정(빨간 칸)이 지도에 있는지"""
    img = np.array(sct.grab(sct.monitors[1]))[:, :, :3].astype(int)
    h, w = img.shape[:2]
    part = img[:int(h * B.MAP_H), :int(w * B.MAP_W)]
    m = (np.abs(part - np.array([85, 85, 255])).max(2) < 30).astype(np.uint8)
    # 칸의 긴 세로줄 두 개 (화면 안의 빨간 안내선은 화면 끝까지 이어져 제외)
    n, _, stats, _ = cv2.connectedComponentsWithStats(m)
    return any(90 < s[3] < 250 and 70 < s[2] < 200 for s in stats[1:n])

def step(name, note):
    B.STATE = f"부활: {note}"
    B.cast(CFG[name], 0.4, 0.08)
    B.wait(float(CFG["gap"]))

def summon(sct):
    """동행자 창에서 '대기'인 전사(1순위) 또는 도적(2순위)을 소환"""
    step("party", "동행자 창 열기")
    gray = E.grab(sct)
    _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(gray, TITLE, cv2.TM_CCOEFF_NORMED))
    if score < 0.8:
        return False
    pick = None
    for n in (0, 1):
        cy = y + 117 + 54 * n
        area = ((gray[cy - 18:cy + 18, x + 500:x + 596] > 140) * 255).astype(np.uint8)
        if cv2.matchTemplate(area, WAITING, cv2.TM_CCOEFF_NORMED).max() > 0.75:
            pick = n
            break
    if pick is None:
        B.cast(CFG["close"])
        return False
    for _ in range(6):
        cur = E.selected_row(E.grab(sct), x + 60, y)
        if cur == pick or B.stopped():
            break
        B.cast("down" if cur is None or cur < pick else "up", 0.4, 0.08)
    if E.selected_row(E.grab(sct), x + 60, y) != pick:
        return False
    step("summon", ("전사" if pick == 0 else "도적") + " 소환")
    step("close", "창 닫기")
    return True

def lock_target(sct):
    for arrow in ("up", "down", "left", "right"):
        B.STATE = f"부활: 대상 고정 ({arrow})"
        B.cast("tab " + arrow + " tab", 0.5, 0.08)
        B.wait(0.8)
        if red_target(sct) or B.stopped():
            return True
        B.cast("esc")
    return False

def walk(sct):
    """지정 좌표까지 한 칸씩 이동"""
    tx, ty = map(int, CFG["goal"].split())
    end = time.time() + 40
    while time.time() < end and not B.stopped():
        pos = B.read_pos(sct)
        if pos == (tx, ty):
            return True
        if pos is None:
            B.wait(0.3)
            continue
        dx, dy = tx - pos[0], ty - pos[1]
        if dx and (abs(dx) >= abs(dy) or int(time.time()) % 4 < 2):
            key = "right" if dx > 0 else "left"
        else:
            key = "down" if dy > 0 else "up"
        B.tap(key)
        time.sleep(0.2)
    return False

def run(stop):
    """성공하면 True"""
    B.STOP = stop
    time.sleep(1)
    with mss.mss() as sct:
        step("wrist_off", "손목 매크로 끄기")
        for _ in range(3):
            step("move", "이동")
            step("revive", "부활하기")
            if not is_dead(sct) or B.stopped():
                break
        if B.stopped() or is_dead(sct):
            B.STATE = "부활에 실패해서 멈춥니다"
            return False
        for _ in range(4):
            if summon(sct) or B.stopped():
                break
            B.STATE = "부활: 소환 다시 시도 대기"
            B.wait(10)
        for _ in range(3):
            if lock_target(sct):
                break
            B.wait(8)
        else:
            B.STATE = "부활: 대상 고정에 실패해서 멈춥니다"
            return False
        if B.stopped():
            return False
        step("wrist", "손목 매크로 켜기")
        if not walk(sct):
            B.STATE = "부활: 좌표까지 못 가서 멈춥니다"
            return False
    return not B.stopped()
