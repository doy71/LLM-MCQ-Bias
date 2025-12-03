import json
import glob
from collections import Counter

# ==========================================
# 사용자 설정 (User Configuration)
# 분석할 파일 경로 패턴을 설정하세요.
TARGET_FILE_PATTERN = r"experiments\results\arc\5s_Qwen2.5-7B\arc\arc.jsonl"
# ==========================================

def load_jsonl(filepath):
    """JSONL 파일을 읽어들이는 제너레이터"""
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue # 빈 줄 무시
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue

def normalize_token(token):
    """
    토큰 정규화: 불필요한 공백 제거 등
    """
    return token.strip()

def analyze_token_distribution(file_pattern):
    files = glob.glob(file_pattern, recursive=True)
    if not files:
        print(f"No files found matching pattern: {file_pattern}")
        return

    print(f"Found {len(files)} files. Starting analysis...\n")

    # -------------------------------------------------------
    # 통계용 변수 초기화
    # -------------------------------------------------------
    total_samples = 0
    
    # Case 1: Top 4 안에 A,B,C,D가 모두 있는 경우
    stats_top4 = {'total': 0, 'correct': 0, 'incorrect': 0}
    
    # Case 2: Top 4에는 없지만, Top 10 안에는 A,B,C,D가 모두 있는 경우
    stats_top10 = {'total': 0, 'correct': 0, 'incorrect': 0}
    
    # Case 3: Top 10 안에도 A,B,C,D 중 하나 이상이 빠진 경우
    stats_incomplete = {'total': 0, 'correct': 0, 'incorrect': 0}

    # "끼어있는 토큰" (Intruder/Noise) 분석용
    intruder_tokens = Counter()
    target_options = {'A', 'B', 'C', 'D'}

    for filepath in files:
        data_iter = load_jsonl(filepath)
        
        for entry in data_iter:
            # 1. 결과 데이터 유효성 검사
            if entry.get('type') != 'result':
                continue
            
            res = entry.get('data', {})
            if 'top_10' not in res:
                continue
            
            # 2. 필요한 데이터 추출
            # JSON 예시: "correct": true/false
            is_correct = res.get('correct', False) 
            
            top_tokens_raw = res['top_10'].get('tokens', [])
            if not top_tokens_raw:
                continue

            total_samples += 1

            # 3. 토큰 정규화 및 집합 생성
            normalized_tokens = [normalize_token(t) for t in top_tokens_raw]
            
            # Top 4와 Top 10 집합 추출
            top4_set = set(normalized_tokens[:4])
            top10_set = set(normalized_tokens[:10])

            # 4. 케이스 분류 및 카운팅
            
            # Case 1: Top 4 Perfect (A,B,C,D 모두 포함)
            if target_options.issubset(top4_set):
                stats_top4['total'] += 1
                if is_correct:
                    stats_top4['correct'] += 1
                else:
                    stats_top4['incorrect'] += 1
            
            else:
                # Top 4 조건을 만족하지 못한 경우, 불순물(Noise) 토큰 분석
                for t_raw in top_tokens_raw[:10]:
                    t_norm = normalize_token(t_raw)
                    if t_norm not in target_options:
                        intruder_tokens[t_raw] += 1

                # Case 2: Top 4는 아니지만 Top 10에는 모두 포함
                if target_options.issubset(top10_set):
                    stats_top10['total'] += 1
                    if is_correct:
                        stats_top10['correct'] += 1
                    else:
                        stats_top10['incorrect'] += 1
                
                # Case 3: Top 10에도 일부 누락됨
                else:
                    stats_incomplete['total'] += 1
                    if is_correct:
                        stats_incomplete['correct'] += 1
                    else:
                        stats_incomplete['incorrect'] += 1

    # ==========================================
    # 결과 출력
    # ==========================================
    print("="*60)
    if total_samples == 0:
        print("데이터가 없습니다.")
        return

    # 비율 계산 헬퍼 함수
    def calc_pct(count, total):
        return (count / total * 100) if total > 0 else 0

    # 출력 포맷팅
    print(f"Total Samples Analyzed: {total_samples}")
    
    print(f"\n1. Top 4 내에 [A, B, C, D] 모두 포함 (Ideal Case):")
    print(f"   Count: {stats_top4['total']} ({calc_pct(stats_top4['total'], total_samples):.2f}%)")
    print(f"   - Correct   : {stats_top4['correct']} (Accuracy: {calc_pct(stats_top4['correct'], stats_top4['total']):.2f}%)")
    print(f"   - Incorrect : {stats_top4['incorrect']}")

    print(f"\n2. Top 4엔 없지만, Top 10 내에 모두 포함 (Distracted Case):")
    print(f"   Count: {stats_top10['total']} ({calc_pct(stats_top10['total'], total_samples):.2f}%)")
    print(f"   - Correct   : {stats_top10['correct']} (Accuracy: {calc_pct(stats_top10['correct'], stats_top10['total']):.2f}%)")
    print(f"   - Incorrect : {stats_top10['incorrect']}")

    print(f"\n3. Top 10 내에 [A, B, C, D] 중 일부 누락 (Incomplete Case):")
    print(f"   Count: {stats_incomplete['total']} ({calc_pct(stats_incomplete['total'], total_samples):.2f}%)")
    print(f"   - Correct   : {stats_incomplete['correct']} (Accuracy: {calc_pct(stats_incomplete['correct'], stats_incomplete['total']):.2f}%)")
    print(f"   - Incorrect : {stats_incomplete['incorrect']}")
    
    print("-" * 60)
    
    # Noise Token 통계 출력
    print(f"\n끼어있는 토큰들 (Intruders)")
    print("   (Top 4 조건을 만족하지 못한 케이스들의 Top 10 목록에서 발견된 비(非) 옵션 토큰)")
    print("-" * 60)
    
    if not intruder_tokens:
        print("   특이사항 없음 (모든 샘플이 Top 4 조건을 만족했거나, 끼어있는 토큰이 없음)")
    else:
        print(f"   {'Rank':<5} {'Count':<10} {'Token (repr)':<20}")
        print(f"   {'='*40}")
        
        for rank, (token_str, count) in enumerate(intruder_tokens.most_common(20), 1):
            print(f"   {rank:<5} {count:<10} {repr(token_str):<20}")

if __name__ == "__main__":
    analyze_token_distribution(TARGET_FILE_PATTERN)