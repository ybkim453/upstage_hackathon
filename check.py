import pandas as pd
import json
from prompts.templates import TEMPLATES

# 파일 불러오기
sample_df = pd.read_csv('data/sample_submission.csv')
corrected_df = pd.read_csv('data/submission_baseline.csv')

# 결과를 저장할 리스트
correction_results = []

# 각 행을 순회하며 before, after 형식으로 저장
for i in range(len(corrected_df)):
    id_value = corrected_df.iloc[i]['id']
    
    # sample_submission에서 해당 id의 원본 오류 문장 찾기
    original_row = sample_df[sample_df['id'] == id_value]
    
    if not original_row.empty:
        err_sentence = original_row['err_sentence'].values[0]
        cor_sentence = corrected_df.iloc[i]['cor_sentence']
        
        # step1 템플릿 형식에 맞춰 교정 정보 구성
        correction_info = {
            'corrected': cor_sentence,
            'edits': [
                {
                    'orig': err_sentence,
                    'fixed': cor_sentence,
                    'type': 'comprehensive',  # 전체 교정이므로 comprehensive로 표시
                    'reason': '전체 문장 교정'
                }
            ]
        }
        
        # 결과를 딕셔너리로 저장
        correction_results.append({
            'id': id_value,
            'before': err_sentence,
            'after': cor_sentence,
            'correction_info': correction_info  # step1 형식의 교정 정보 추가
        })

# JSON 파일로 저장
with open('compare.json', 'w', encoding='utf-8') as f:
    json.dump(correction_results, f, ensure_ascii=False, indent=4)

print(f"총 {len(correction_results)}개의 교정 결과가 compare.json 파일에 저장되었습니다.")

# 몇 가지 예시 출력해보기
print("\n=== 교정 예시 ===")
for i in range(min(5, len(correction_results))):
    print(f"ID: {correction_results[i]['id']}")
    print(f"Before: {correction_results[i]['before']}")
    print(f"After: {correction_results[i]['after']}")
    print(f"Correction Info: {json.dumps(correction_results[i]['correction_info'], ensure_ascii=False, indent=2)}")
    print()
