import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold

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
    
    # 결과 저장용 딕셔너리
    results = {}
    
    # 교차 검증 실행 여부
    run_cv = True
    
    if run_cv:
        # 교차 검증 수행
        print("\n=== 교차 검증 실험 ===")
        
        # 반복 k-fold 교차 검증 설정
        n_repeats = 3  # 반복 횟수
        k_folds = 5    # 폴드 수
        
        # 각 템플릿별 교차 검증 결과 저장
        cv_results = {
            'step1': {'recall': [], 'precision': []},
            'step3': {'recall': [], 'precision': []},
            'multistep': {'recall': [], 'precision': []}
        }
        
        # 반복 k-fold 교차 검증 수행
        for repeat in range(n_repeats):
            print(f"\n=== 반복 {repeat+1}/{n_repeats} ===")
            
            # 데이터 섞기 (다른 시드 사용)
            shuffled_data = toy_data.sample(frac=1, random_state=42+repeat).reset_index(drop=True)
            
            # k-fold 분할
            kf = KFold(n_splits=k_folds, shuffle=False)  # 이미 섞였으므로 False
            
            # 각 폴드에 대한 교차 검증 수행
            for fold, (train_idx, valid_idx) in enumerate(kf.split(shuffled_data)):
                print(f"\n=== 반복 {repeat+1}/{n_repeats}, Fold {fold+1}/{k_folds} ===")
                fold_train = shuffled_data.iloc[train_idx].reset_index(drop=True)
                fold_valid = shuffled_data.iloc[valid_idx].reset_index(drop=True)
                
                # step1 템플릿 실험
                print(f"\n[step1 R{repeat+1}F{fold+1} 실험]")
                config = ExperimentConfig(
                    template_name='step1',
                    temperature=0.0,
                    batch_size=5,
                    experiment_name=f"cv_experiment_step1_r{repeat+1}f{fold+1}"
                )
                runner = ExperimentRunner(config, api_key)
                fold_result = runner.run_template_experiment(fold_train, fold_valid)
                cv_results['step1']['recall'].append(fold_result['valid_recall']['recall'])
                cv_results['step1']['precision'].append(fold_result['valid_recall']['precision'])
                
                # step3 템플릿 실험
                print(f"\n[step3 R{repeat+1}F{fold+1} 실험]")
                config = ExperimentConfig(
                    template_name='step3',
                    temperature=0.0,
                    batch_size=5,
                    experiment_name=f"cv_experiment_step3_r{repeat+1}f{fold+1}"
                )
                runner = ExperimentRunner(config, api_key)
                fold_result = runner.run_template_experiment(fold_train, fold_valid)
                cv_results['step3']['recall'].append(fold_result['valid_recall']['recall'])
                cv_results['step3']['precision'].append(fold_result['valid_recall']['precision'])
                
                # 멀티스텝 실험
                print(f"\n[멀티스텝 R{repeat+1}F{fold+1} 실험]")
                config = ExperimentConfig(
                    template_name='step1',  # 첫 단계 템플릿으로 설정
                    temperature=0.0,
                    batch_size=5,
                    experiment_name=f"cv_experiment_multistep_r{repeat+1}f{fold+1}"
                )
                runner = ExperimentRunner(config, api_key)
                fold_result = runner.run_multistep_experiment(fold_train, fold_valid)
                cv_results['multistep']['recall'].append(fold_result['valid_recall']['recall'])
                cv_results['multistep']['precision'].append(fold_result['valid_recall']['precision'])
        
        # 교차 검증 결과 평균 및 표준편차 계산
        print("\n=== 반복 교차 검증 결과 요약 ===")
        for template in cv_results.keys():
            recalls = cv_results[template]['recall']
            precisions = cv_results[template]['precision']
            
            mean_recall = np.mean(recalls)
            std_recall = np.std(recalls)
            mean_precision = np.mean(precisions)
            std_precision = np.std(precisions)
            
            print(f"\n[{template} 교차 검증 결과 (총 {n_repeats*k_folds}회)]")
            print(f"평균 Recall: {mean_recall:.2f}% (±{std_recall:.2f})")
            print(f"평균 Precision: {mean_precision:.2f}% (±{std_precision:.2f})")
            
        # 최고 성능 템플릿 선택
        mean_recalls = {
            template: np.mean(cv_results[template]['recall']) 
            for template in cv_results.keys()
        }
        best_template = max(mean_recalls, key=mean_recalls.get)
        print(f"\n교차 검증 기준 최고 성능 템플릿: {best_template}")
        print(f"평균 Recall: {mean_recalls[best_template]:.2f}%")
        
    else:
        # 기존 실험 코드
        # train/valid 분할
        train_data, valid_data = train_test_split(
            toy_data,
            test_size=0.2,
            random_state=42
        )
        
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