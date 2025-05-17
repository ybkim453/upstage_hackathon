import os
import time
import json
import pandas as pd
from tqdm import tqdm
from typing import Dict, List
import requests

from config import ExperimentConfig
from prompts.templates import TEMPLATES
from utils.metrics import evaluate_correction

class ExperimentRunner:
    def __init__(self, config: ExperimentConfig, api_key: str):
        self.config = config
        self.api_key = api_key
        self.template = TEMPLATES[config.template_name]
        self.api_url = config.api_url
        self.model = config.model
    
    def _make_prompt(self, text: str) -> str:
        """프롬프트 생성"""
        if self.config.template_name == 'step1':
            return f"""다음 문장의 **맞춤법·띄어쓰기·문장부호 오류**를 고치십시오. 
문장의 의미·어투·시제를 바꾸면 안 됩니다.

## 출력 JSON 스키마
{{
  "corrected": "<교정된 문장>",
  "edits": [
    {{
      "orig": "<원문 부분>",
      "fixed": "<교정 후>",
      "type": "<오류 유형>",  // 띄어쓰기|조사|어미|철자|부호
      "reason": "<규정 근거 간략 설명>"
    }}, …
  ]
}}

## 교정할 문장
{text}"""
        elif self.config.template_name == 'step2':
            return f"""아래 JSON 교정 결과가 **KR_ORTHOGRAPHY_RULES**를 모두 만족하는지 검사하십시오. 
오류가 남아 있다면 어떤 규정을 위반했는지 기술하고, 문장이 완벽하면 `flagged=false`만 리턴하십시오.

## 출력 예시
{{
  "flagged": false
}}
또는
{{
  "flagged": true,
  "issues": ["조사 붙임 오류", "띄어쓰기 오류"]
}}

## 입력 JSON
{text}"""
        elif self.config.template_name == 'step3':
            return f"""아래 입력은 2단계 검사 결과입니다.
1. `flagged=false` ⇒ 아무 수정 없이 `corrected`만 그대로 출력.
2. `flagged=true`  ⇒ 지적된 규정 위반을 **최소한의 수정**으로 바로잡고, 
교정이 완료된 단일 문장만 출력.

{text}"""
        else:
            return self.template.format(text=text)
    
    def _call_api_single(self, prompt: str) -> str:
        """단일 문장에 대한 API 호출"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        data = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": TEMPLATES['system']},
                {"role": "user", "content": prompt}
            ]
        }
        response = requests.post(self.api_url, headers=headers, json=data)
        response.raise_for_status()
        results = response.json()
        return results["choices"][0]["message"]["content"]

    def run(self, data: pd.DataFrame) -> pd.DataFrame:
        """데이터셋에 대한 실험 실행"""
        results = []
        for _, row in tqdm(data.iterrows(), total=len(data)):
            try:
                current_text = row['err_sentence']
                
                # 1단계: 맞춤법과 띄어쓰기 교정
                step1_prompt = self._make_prompt(current_text)
                step1_result = self._call_api_single(step1_prompt)
                
                try:
                    step1_json = json.loads(step1_result)
                    current_text = step1_json.get('corrected', step1_result.strip())
                except json.JSONDecodeError:
                    current_text = step1_result.strip()
                
                # 2단계: 규칙 검증
                step2_prompt = self._make_prompt(current_text)
                step2_result = self._call_api_single(step2_prompt)
                
                try:
                    step2_json = json.loads(step2_result)
                    if step2_json.get('flagged', False):
                        # 오류가 있는 경우 3단계로 진행
                        step3_prompt = self._make_prompt(current_text)
                        step3_result = self._call_api_single(step3_prompt)
                        current_text = step3_result.strip()
                except json.JSONDecodeError:
                    # JSON 파싱 실패 시 현재까지의 결과 유지
                    pass
                
                results.append({
                    'id': row['id'],
                    'cor_sentence': current_text
                })
                
            except Exception as e:
                print(f"Error processing row {row['id']}: {str(e)}")
                # 오류 발생 시 원문 그대로 반환
                results.append({
                    'id': row['id'],
                    'cor_sentence': row['err_sentence']
                })
        return pd.DataFrame(results)

    def run_experiment(self, train_data: pd.DataFrame, valid_data: pd.DataFrame) -> Dict:
        """실험 실행"""
        print(f"\n=== {self.config.template_name} 템플릿 실험 ===")
        
        # 학습 데이터로 실험
        print("\n[학습 데이터 실험]")
        train_results = self.run(train_data)
        train_recall = evaluate_correction(train_data, train_results)
        
        # 검증 데이터로 실험
        print("\n[검증 데이터 실험]")
        valid_results = self.run(valid_data)
        valid_recall = evaluate_correction(valid_data, valid_results)
        
        return {
            'train_recall': train_recall,
            'valid_recall': valid_recall,
            'train_results': train_results,
            'valid_results': valid_results
        } 