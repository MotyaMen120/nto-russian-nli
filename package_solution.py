"""Package the offline solver, measured results and compact initial model weights."""
import argparse
import json
from pathlib import Path
import shutil
import zipfile
import hashlib

FILES = ['run_solution.py', 'solution.py', 'train_transformer_nli_v2.py',
         'offline_entry.py', 'test_run_solution.py', 'pack_pretrained.py', 'test_pack_pretrained.py',
         'verify_run.py', 'train_sparse.py', 'finalize_solution.py', 'prepare_structural.py',
         'train_pair_rank.py','test_pair_inputs.py','test_frozen_recipe.py']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=Path('compact_run'))
    args = parser.parse_args()
    run = args.run
    report = json.loads((run/'report.json').read_text(encoding='utf-8'))
    if not report.get('complete'):
        raise RuntimeError('The five-fold run must finish before packaging')
    final_report = json.loads((run/'final_report.json').read_text(encoding='utf-8'))
    if not final_report.get('complete'):
        raise RuntimeError('The final ensemble must finish before packaging')
    manifest = json.loads((run/'manifest.json').read_text(encoding='utf-8'))
    digest = lambda name:hashlib.sha256(Path(name).read_bytes()).hexdigest()
    if final_report['source_sha256']!=digest('finalize_solution.py'):
        raise RuntimeError('Finalizer source changed after validation')
    restoration = json.loads(Path('restored_model/restoration.json').read_text(encoding='utf-8'))
    if manifest['model_files']['model.safetensors'] != restoration['restored_sha256']:
        raise RuntimeError('This run did not train from the packed/restored pretrained weights')
    destination = Path('final_solution')
    destination.mkdir(exist_ok=True)
    recipe = {'parameters':final_report['selected'],'train_sha':manifest['train_sha'],
        'model_sha':manifest['model_files']['model.safetensors'],'sources':manifest['sources'],
        'finalizer_sha':final_report['source_sha256'],'sparse_sha':digest('train_sparse.py'),
        'rank_sha':digest('train_pair_rank.py'),
        'training':{key:manifest[key] for key in ['epochs','max_length','batch_size','eval_batch_size',
            'accumulation','lr','seed','precision','gradient_checkpointing']}}
    (destination/'recipe.json').write_text(json.dumps(recipe,ensure_ascii=False,indent=2),encoding='utf-8')
    if (run/'validation_report.json').exists():
        shutil.copyfile(run/'validation_report.json',destination/'validation_report.json')
    else:
        shutil.copyfile(run/'final_report.json',destination/'validation_report.json')
    for name in FILES:
        shutil.copyfile(name, destination/name)
    for name in ['report.json','manifest.json','environment.json','input_lengths.json','timing.json']:
        shutil.copyfile(run/name,destination/name)
    for name in ['final_report.json','verification.json','sparse_report.json','structural_baseline.json','memory_profile.json',
                 'timing_complete.json','timing_aggregate.json',
                 'pair_rank_report.json','pair_rank_input_lengths.json']:
        if (run/name).exists():
            shutil.copyfile(run/name,destination/name)
    if Path('smoke_fp16_verified/smoke.json').exists():
        shutil.copyfile('smoke_fp16_verified/smoke.json',destination/'smoke_fp16.json')
    for path in run.glob('fold_*_metrics.json'):
        shutil.copyfile(path,destination/path.name)
    for path in run.glob('pair_rank_fold_*_metrics.json'):
        shutil.copyfile(path,destination/path.name)
    packed = destination/'packed_model'
    packed.mkdir(exist_ok=True)
    for path in Path('packed_model').iterdir():
        if path.is_file():
            shutil.copyfile(path,packed/path.name)
    packing = json.loads((packed/'packing.json').read_text(encoding='utf-8'))
    packing['expected_restored_sha256'] = restoration['restored_sha256']
    (packed/'packing.json').write_text(json.dumps(packing,indent=2),encoding='utf-8')
    shutil.copyfile(run/'submission_final.csv', 'submission_final.csv')
    requirements = '\n'.join([
        'numpy==2.4.4','pandas==2.3.2','scipy==1.16.2','scikit-learn==1.7.0',
        'catboost==1.2.8','torch==2.6.0','transformers==5.23.0',
        'safetensors==0.8.0','tokenizers==0.23.3','accelerate==1.15.0',
    ])+'\n'
    (destination/'requirements.txt').write_text(requirements,encoding='utf-8')
    readme = '''Офлайн-решение NLI

1. Требуется Python 3.12, PyTorch с CUDA и библиотеки из requirements.txt.
   Библиотеки должны быть установлены заранее: скрипт не обращается к сети.
   В Windows используйте py -3.12 вместо python, если python открывает Microsoft Store.
2. Поместите train.csv и test.csv в отдельную папку данных. Поддерживаются также
   исходные имена train (2).csv и test (2).csv.
3. Компактная предобученная модель включена в packed_model/ внутри архива.
   Это mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 с блочным четырёхбитным
   хранением матриц. Перед обучением скрипт восстанавливает FP16-веса локально
   в restored_model/ и проверяет SHA-256. Ничего скачивать не нужно.
4. Из папки с кодом выполните:
   python -m unittest -v test_run_solution test_pack_pretrained test_pair_inputs test_frozen_recipe
   python offline_entry.py --data-dir ПАПКА_ДАННЫХ --output result --epochs EPOCHS_VALUE --batch-size 4 --accumulation 4 --gradient-checkpointing
5. Результат: result/submission_final.csv. В нём id,label и одна строка на каждый test id.
   Весь запуск включает подготовку, обучение пяти моделей и предсказание.
   Старые кэши, старые CSV ответов и pseudo-labels не требуются.
   Финальная смесь и параметры обучения зафиксированы в recipe.json.
   Линейная и парная модели с нулевым весом не обучаются повторно.
   Для повторения полного локального подбора ансамбля
   добавьте --validate-ensemble (потребуется больше времени).
6. Повторите ту же команду для продолжения завершённых фолдов. При изменении кода,
   данных или параметров укажите новую --output; несовместимые кэши отвергаются.
   Незавершённый запуск не выдаёт файл с частичными ответами.
7. Для проверки подготовки без обучения добавьте --prepare-only.
   Для короткой проверки GPU используйте отдельную --output smoke и
   --folds 0 --smoke-steps 24. Такой запуск не формирует файл ответов.

Валидация: все утверждения одного поста находятся в одном фолде. Нейросетевая
модель и независимый CatBoost обучаются только на других фолдах. CatBoost не
использует предсказания нейросети при обучении. Последние две эпохи усредняются
с фиксированными весами. В отчёте перечислены девять проверенных рецептов
финального смешивания/декодирования и ещё семь вариантов с независимой линейной
моделью, а затем пять весов нейросетевого парного классификатора.
Парный классификатор учится два прохода на трёх фолдах; при обучении используются
только пары supported/contradicted из тренировочных постов соответствующего фолда.
На проверке метки пар не используются. Каждое утверждение оценивается отдельно
в нативном NLI-формате; сравнивается разность логитов supported и contradicted.
Перестановка утверждений меняет вероятность на 1-p по определению.
Выбор лучшего рецепта по OOF может немного завышать оценку.
Результат рейтинга неизвестен до отправки на платформу.

Архив включает код, токенизатор и компактные начальные веса; датасеты берутся
из предоставленных организатором файлов. Обучение действительно выполнялось
из восстановленных компактных весов. Подменять их исходными весами нельзя:
сжатие в четыре бита вносит погрешность и меняет начальное состояние модели.

Фактические версии и GPU: environment.json. Время: timing.json и fold_*_metrics.json
исходного запуска. NVIDIA T4 непосредственно не тестировалась.
Используется FP16 с GradScaler, совместимый с T4. Для независимой проверки
сохранённых фолдов и CSV: python verify_run.py --run result --data-dir ПАПКА_ДАННЫХ.
'''
    (destination/'README.txt').write_text(readme.replace('EPOCHS_VALUE',str(manifest['epochs'])),encoding='utf-8')
    (destination/'AI_usage.txt').write_text(
        'В этой итерации использовался OpenAI Codex: аудит существующих скриптов, '
        'разработка подготовки входов, обучение и проверка локальных запусков, '
        'тесты, упаковка исходников. Данные для обучения взяты из предоставленного train.csv. '
        'Использована уже находившаяся в локальном кэше предобученная модель mDeBERTa. '
        'Внешние исходные записи и ответы не разыскивались. Внешние LLM API '
        'во время запуска решения не использовались. Это описание действий этой итерации, '
        'а не заполненная анкета организатора и не описание всей прошлой работы участника.\n',
        encoding='utf-8')
    archive = Path('solution_code.zip')
    approved = set(FILES+['README.txt','AI_usage.txt','requirements.txt','report.json','manifest.json',
        'environment.json','input_lengths.json','timing.json','verification.json','smoke_fp16.json',
        'final_report.json','sparse_report.json','structural_baseline.json','memory_profile.json',
        'pair_rank_report.json','pair_rank_input_lengths.json','recipe.json','validation_report.json',
        'timing_complete.json','timing_aggregate.json'])
    temporary_archive = archive.with_suffix('.tmp')
    with zipfile.ZipFile(temporary_archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for path in sorted(destination.rglob('*')):
            relative = path.relative_to(destination)
            if path.is_file() and (relative.parts[0]=='packed_model' or str(relative) in approved
                                   or (len(relative.parts)==1 and path.name.startswith(('fold_','pair_rank_fold_')) and path.suffix=='.json')):
                z.write(path,relative)
    assert temporary_archive.stat().st_size < 200_000_000
    temporary_archive.replace(archive)
    print(f'{archive}: {archive.stat().st_size} bytes')
    print('Submission: submission_final.csv')


if __name__=='__main__':
    main()
