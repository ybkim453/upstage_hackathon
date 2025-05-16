import os
import pandas as pd
from sklearn.model_selection import train_test_split

from config import ExperimentConfig
from prompts.templates import TEMPLATES
from utils.experiment import ExperimentRunner
from utils.metrics import evaluate_correction

def main():
    # API 키 로드
    api_key = 'up_GInRi9LkQ2kzt9OgHMLrC5GXApqOo'
    
    # 데이터 로드
    train = pd.read_csv(os.path.join('data', 'train.csv'))
    test = pd.read_csv(os.path.join('data', 'test.csv'))
    
    # 토이 데이터셋 생성
    toy_data = train.sample(n=100, random_state=42).reset_index(drop=True)
    
    # train/valid 분할
    train_data, valid_data = train_test_split(
        toy_data,
        test_size=0.2,
        random_state=42
    )
    
    # 결과 저장용 딕셔너리
    results = {}
    
    # 1. 각 단계별 개별 실험
    print("\n=== 각 단계별 개별 실험 ===")
    for step in ['step1', 'step2', 'step3']:
        print(f"\n[{step} 단계 실험]")
        config = ExperimentConfig(
            template_name=step,
            temperature=0.0,
            batch_size=5,
            experiment_name=f"toy_experiment_{step}"
        )
        runner = ExperimentRunner(config, api_key)
        results[step] = runner.run_template_experiment(train_data, valid_data)
    
    # 2. 3단계 멀티스텝 실험
    print("\n=== 3단계 멀티스텝 실험 ===")
    config = ExperimentConfig(
        template_name='step1',  # 첫 단계 템플릿으로 설정
        temperature=0.0,
        batch_size=5,
        experiment_name="toy_experiment_multistep"
    )
    runner = ExperimentRunner(config, api_key)
    results['multistep'] = runner.run_multistep_experiment(train_data, valid_data)
    
    # 결과 비교
    print("\n=== 실험 결과 비교 ===")
    
    # 1) 각 단계별 성능
    print("\n[각 단계별 성능]")
    for step in ['step1', 'step2', 'step3']:
        print(f"\n{step} 단계:")
        print("Train Recall:", f"{results[step]['train_recall']['recall']:.2f}%")
        print("Train Precision:", f"{results[step]['train_recall']['precision']:.2f}%")
        print("Valid Recall:", f"{results[step]['valid_recall']['recall']:.2f}%")
        print("Valid Precision:", f"{results[step]['valid_recall']['precision']:.2f}%")
    
    # 2) 멀티스텝 성능
    print("\n[멀티스텝 성능]")
    print("Train Recall:", f"{results['multistep']['train_recall']['recall']:.2f}%")
    print("Train Precision:", f"{results['multistep']['train_recall']['precision']:.2f}%")
    print("Valid Recall:", f"{results['multistep']['valid_recall']['recall']:.2f}%")
    print("Valid Precision:", f"{results['multistep']['valid_recall']['precision']:.2f}%")
    
    # 최고 성능 단계 찾기
    best_step = max(
        ['step1', 'step2', 'step3', 'multistep'],
        key=lambda x: results[x]['valid_recall']['recall']
    )
    
    print(f"\n최고 성능 단계: {best_step}")
    print(f"Valid Recall: {results[best_step]['valid_recall']['recall']:.2f}%")
    print(f"Valid Precision: {results[best_step]['valid_recall']['precision']:.2f}%")
    
    """
    # 최고 성능 템플릿으로 제출 파일 생성
    print("\n=== 테스트 데이터 예측 시작 ===")
    config = ExperimentConfig(
        template_name=best_template,
        temperature=0.0,
        batch_size=5,
        experiment_name="final_submission"
    )
    
    runner = ExperimentRunner(config, api_key)
    test_results = runner.run(test)
    
    output = pd.DataFrame({
        'id': test['id'],
        'cor_sentence': test_results['cor_sentence']
    })
    
    output.to_csv("submission_baseline.csv", index=False)
    print("\n제출 파일이 생성되었습니다: submission_baseline.csv")
    print(f"사용된 템플릿: {best_template}")
    print(f"예측된 샘플 수: {len(output)}")
    """

if __name__ == "__main__":
    main()