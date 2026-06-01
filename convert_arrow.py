import pyarrow.ipc as ipc
import pandas as pd
import os
import glob

# 找到 arrow 文件夹（修改为你的实际路径）
arrow_dir = './ChnSentiCorp'   # 如果是当前目录下的 ChnSentiCorp 文件夹

# 获取所有 .arrow 文件
arrow_files = glob.glob(os.path.join(arrow_dir, '*.arrow'))

if not arrow_files:
    print(f"在 '{arrow_dir}' 中未找到 .arrow 文件，请修改 arrow_dir 变量为实际路径。")
    exit()

print(f"找到 {len(arrow_files)} 个 Arrow 文件：")
for f in arrow_files:
    print(f"  - {f}")

dfs = []
for file in arrow_files:
    print(f"正在读取 {os.path.basename(file)} ...")
    with open(file, 'rb') as f:
        reader = ipc.open_file(f)
        table = reader.read_all()
        df = table.to_pandas()
        dfs.append(df)
        print(f"  -> {len(df)} 条数据, 列名: {list(df.columns)}")

# 合并
df_all = pd.concat(dfs, ignore_index=True)
print(f"\n合并后总数据量: {len(df_all)} 条")

# 列名适配（根据打印结果可能需微调）
if 'text' in df_all.columns and 'label' in df_all.columns:
    df_all = df_all[['text', 'label']]
    df_all.columns = ['review', 'label']
elif 'sentence' in df_all.columns and 'label' in df_all.columns:
    df_all = df_all[['sentence', 'label']]
    df_all.columns = ['review', 'label']
else:
    print("列名不是预期的 text/label 或 sentence/label，将使用前两列作为 review 和 label。")
    df_all = df_all.iloc[:, :2]
    df_all.columns = ['review', 'label']

# 如果存在 source 列且只想留微博评论
if 'source' in df_all.columns:
    weibo = df_all[df_all['source'].astype(str).str.lower().str.contains('weibo')]
    if len(weibo) > 0:
        df_all = weibo
        print(f"已筛选微博评论，剩余 {len(df_all)} 条")

# 保存
os.makedirs('data', exist_ok=True)
df_all.to_csv('data/weibo_senti.csv', index=False, encoding='utf-8')
print(f"\n成功！data/weibo_senti.csv 已生成，共 {len(df_all)} 条记录。")
print("现在可以运行 python -m src.main")