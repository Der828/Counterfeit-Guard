import requests, os, sys
from pathlib import Path

BASE = 'http://127.0.0.1:8899/api'
test_dir = r'serving\uploads\test'

# Ensure test files exist
test_dir_path = Path(test_dir)
test_dir_path.mkdir(parents=True, exist_ok=True)
(test_dir_path / "empty.mp4").write_bytes(b"")
(test_dir_path / "fake.txt").write_text("not a video")
(test_dir_path / "corrupt.mp4").write_text("corrupted video data")

results = []

# Test 1: Empty file
print('=== TEST 1: Empty file (0 bytes) ===')
r = requests.post(f'{BASE}/detect', files={'file': ('empty.mp4', open(os.path.join(test_dir,'empty.mp4'),'rb'), 'video/mp4')}, data={'num_frames': '16'})
detail = r.json().get('detail','')
print(f'Status: {r.status_code} | {detail}')
results.append(('Empty file -> 400', r.status_code == 400))

# Test 2: Non-video format
print('=== TEST 2: Non-video format (.txt) ===')
r = requests.post(f'{BASE}/detect', files={'file': ('fake.txt', open(os.path.join(test_dir,'fake.txt'),'rb'), 'text/plain')}, data={'num_frames': '16'})
detail = r.json().get('detail','')
print(f'Status: {r.status_code} | {detail}')
results.append(('Non-video .txt -> 400', r.status_code == 400))

# Test 3: Corrupted video
print('=== TEST 3: Corrupted video bytes ===')
r = requests.post(f'{BASE}/detect', files={'file': ('corrupt.mp4', open(os.path.join(test_dir,'corrupt.mp4'),'rb'), 'video/mp4')}, data={'num_frames': '16'})
detail = r.json().get('detail','')
print(f'Status: {r.status_code} | {detail}')
results.append(('Corrupted video -> 400', r.status_code == 400))

# Test 4: Real video (normal flow)
print('=== TEST 4: Real video (normal flow) ===')
real_vid = r'data\raw\Celeb-DF_v2\Celeb-real\id0_0000.mp4'
if os.path.exists(real_vid):
    r = requests.post(f'{BASE}/detect', files={'file': ('test.mp4', open(real_vid,'rb'), 'video/mp4')}, data={'num_frames': '8'}, timeout=120)
    j = r.json()
    print(f'Status: {r.status_code} | verdict: {j.get("verdict")} | confidence: {j.get("confidence")}')
    results.append(('Real video -> 200', r.status_code == 200))
else:
    print(f'Real video not found')
    results.append(('Real video -> 200', False))

# Test 5: Health check
print('=== TEST 5: Health check ===')
r = requests.get(f'{BASE}/health')
print(f'Status: {r.status_code} | {r.json()}')
results.append(('Health check', r.status_code == 200 and r.json().get('model_loaded')))

# Test 6: Frontend serves
print('=== TEST 6: Frontend serves (port 8899, production mode) ===')
r = requests.get('http://127.0.0.1:8899/', timeout=10)
print(f'Status: {r.status_code}')
results.append(('Frontend (8899) -> 200', r.status_code == 200))

# Test 7: Frontend proxies API
print('=== TEST 7: API direct (port 8899) ===')
r = requests.get('http://127.0.0.1:8899/api/health', timeout=10)
print(f'Status: {r.status_code} | {r.json()}')
results.append(('API direct (8899)', r.status_code == 200))

# Summary
print()
print('=' * 50)
print('E2E ROBUSTNESS TEST SUMMARY')
print('=' * 50)
passed = 0
for name, ok in results:
    status = 'PASS' if ok else 'FAIL'
    print(f'  [{status}] {name}')
    if ok: passed += 1
print(f'\n{passed}/{len(results)} tests passed')
sys.exit(0 if passed == len(results) else 1)
