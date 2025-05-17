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
            prompt = self._make_prompt(row['err_sentence'])
            response = self._call_api_single(prompt)
            
            # JSON 응답 파싱
            try:
                if self.config.template_name == 'step1':
                    # step1은 JSON 형식의 응답
                    result_json = json.loads(response)
                    corrected = result_json['corrected']
                elif self.config.template_name == 'step2':
                    # step2는 JSON 형식의 검증 결과
                    result_json = json.loads(response)
                    corrected = row['err_sentence']  # 검증 단계에서는 원문 유지
                elif self.config.template_name == 'step3':
                    # step3는 최종 교정문 또는 원문 유지
                    corrected = response.strip()
                else:
                    corrected = response.strip()
            except json.JSONDecodeError:
                # JSON 파싱 실패 시 원본 응답 사용
                corrected = response.strip()
            
            results.append({
                'id': row['id'],
                'cor_sentence': corrected
            })
        return pd.DataFrame(results)
        
    def run_multistep(self, data: pd.DataFrame) -> pd.DataFrame:
        """3단계 API 호출을 통한 단계적 교정 실행"""
        results = []
        for _, row in tqdm(data.iterrows(), total=len(data)):
            try:
                # 1단계: 맞춤법과 띄어쓰기 교정
                step1_prompt = self._make_prompt(row['err_sentence'])
                step1_result = self._call_api_single(step1_prompt)
                
                # JSON 파싱 시도
                try:
                    step1_json = json.loads(step1_result)
                except json.JSONDecodeError:
                    # JSON 파싱 실패 시 대체 응답 만들기
                    step1_json = {
                        "corrected": step1_result.strip(),
                        "edits": []
                    }
                
                # 2단계: 규칙 검증
                step2_prompt = self._make_prompt(json.dumps(step1_json, ensure_ascii=False))
                step2_result = self._call_api_single(step2_prompt)
                
                # JSON 파싱 시도
                try:
                    step2_json = json.loads(step2_result)
                except json.JSONDecodeError:
                    # JSON 파싱 실패 시 대체 응답 만들기
                    step2_json = {
                        "flagged": False
                    }
                
                # 3단계: 최종 확정 또는 재교정
                step3_prompt = self._make_prompt(json.dumps(step2_json, ensure_ascii=False))
                final_result = self._call_api_single(step3_prompt)
                
                results.append({
                    'id': row['id'],
                    'cor_sentence': final_result.strip(),
                    'step1_result': step1_json,
                    'step2_result': step2_json
                })
            except Exception as e:
                print(f"Error processing row {row['id']}: {str(e)}")
                # 오류 발생 시 원문 그대로 반환
                results.append({
                    'id': row['id'],
                    'cor_sentence': row['err_sentence'],
                    'step1_result': {},
                    'step2_result': {}
                })
        return pd.DataFrame(results)

    def run_template_experiment(self, train_data: pd.DataFrame, valid_data: pd.DataFrame) -> Dict:
        """템플릿별 실험 실행"""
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
        
    def run_multistep_experiment(self, train_data: pd.DataFrame, valid_data: pd.DataFrame) -> Dict:
        """3단계 API 호출을 사용한 실험 실행"""
        print(f"\n=== 3단계 API 호출 실험 ===")
        
        # 학습 데이터로 실험
        print("\n[학습 데이터 실험]")
        train_results = self.run_multistep(train_data)
        train_recall = evaluate_correction(train_data, train_results)
        
        # 검증 데이터로 실험
        print("\n[검증 데이터 실험]")
        valid_results = self.run_multistep(valid_data)
        valid_recall = evaluate_correction(valid_data, valid_results)
        
        return {
            'train_recall': train_recall,
            'valid_recall': valid_recall,
            'train_results': train_results,
            'valid_results': valid_results
        } 