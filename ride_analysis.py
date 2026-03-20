import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

np.random.seed(42)
random.seed(42)

areas = ['A区', 'B区', 'C区', 'D区', 'E区', 'F区', 'G区', 'H区']

def generate_ride_data(num_records=2000):
    data = []
    start_date = datetime(2024, 3, 18)
    
    for i in range(num_records):
        order_id = f'ORD{str(i+1).zfill(6)}'
        
        day_offset = random.randint(0, 6)
        hour = random.randint(0, 23)
        minute = random.randint(0, 59)
        
        if hour in [7, 8, 17, 18]:
            weight = 2.5
        elif hour in range(9, 17):
            weight = 1.5
        else:
            weight = 1.0
        
        ride_time = start_date + timedelta(days=day_offset, hours=hour, minutes=minute)
        
        duration = np.random.lognormal(mean=3.5, sigma=0.5)
        duration = max(1, min(150, duration))
        
        base_fare = 10
        fare = base_fare + duration * 2.5 + np.random.uniform(-5, 10)
        fare = max(8, round(fare, 1))
        
        start_area = random.choice(areas)
        end_area = random.choice([a for a in areas if a != start_area])
        
        data.append({
            '订单ID': order_id,
            '起点区域': start_area,
            '终点区域': end_area,
            '出行时长(分钟)': round(duration, 1),
            '车费': fare,
            '出行时间': ride_time
        })
    
    return pd.DataFrame(data)

print("=" * 60)
print("一、数据生成")
print("=" * 60)

df = generate_ride_data(2000)
print(f"\n原始数据记录数: {len(df)}")
print(f"\n数据样例(前5行):")
print(df.head())
print(f"\n数据基本统计:")
print(df[['出行时长(分钟)', '车费']].describe())

print("\n" + "=" * 60)
print("二、数据处理")
print("=" * 60)

print(f"\n原始记录数: {len(df)}")

df_clean = df[(df['出行时长(分钟)'] > 2) & (df['出行时长(分钟)'] < 120)]
removed_count = len(df) - len(df_clean)
print(f"过滤异常记录数: {removed_count}")
print(f"过滤后记录数: {len(df_clean)}")

df_clean = df_clean.copy()
df_clean['小时'] = df_clean['出行时间'].dt.hour
df_clean['日期'] = df_clean['出行时间'].dt.date

hourly_stats = df_clean.groupby('小时').agg(
    订单总量=('订单ID', 'count'),
    平均车费=('车费', 'mean')
).reset_index()

print(f"\n每小时订单量和平均车费统计:")
print(hourly_stats.to_string(index=False))

print("\n" + "=" * 60)
print("三、统计分析")
print("=" * 60)

total_orders = len(df_clean)

morning_peak = df_clean[df_clean['小时'].isin([7, 8])]
morning_peak_count = len(morning_peak)
morning_peak_ratio = morning_peak_count / total_orders * 100

evening_peak = df_clean[df_clean['小时'].isin([17, 18])]
evening_peak_count = len(evening_peak)
evening_peak_ratio = evening_peak_count / total_orders * 100

print(f"\n总订单数: {total_orders}")
print(f"\n早高峰(7:00-9:00)订单数: {morning_peak_count}")
print(f"早高峰订单占比: {morning_peak_ratio:.2f}%")
print(f"\n晚高峰(17:00-19:00)订单数: {evening_peak_count}")
print(f"晚高峰订单占比: {evening_peak_ratio:.2f}%")
print(f"\n高峰期总订单占比: {morning_peak_ratio + evening_peak_ratio:.2f}%")

df_clean['区域对'] = df_clean['起点区域'] + ' → ' + df_clean['终点区域']
route_stats = df_clean.groupby('区域对').size().reset_index(name='订单量')
route_stats = route_stats.sort_values('订单量', ascending=False)

print(f"\n订单量最高的3个热门出行区域对:")
top3_routes = route_stats.head(3)
for idx, row in enumerate(top3_routes.itertuples(), 1):
    print(f"  第{idx}名: {row.区域对} - 订单量: {row.订单量}")

print("\n" + "=" * 60)
print("四、可视化说明")
print("=" * 60)

print("""
【柱状图展示「各小时订单量」的优势】

1. 直观对比: 柱状图的高度差异能直观展示不同时段订单量的多少，
   一眼就能看出哪个时段订单最多、哪个时段最少。

2. 时间序列展示: 按小时顺序排列的柱状图能清晰展示一天中订单量
   的变化趋势，便于识别高峰和低谷时段。

3. 易于识别异常: 可以快速发现数据中的异常值或特殊模式，
   如某个小时的订单量突然异常增高或降低。

4. 量化精确: 柱状图可以配合Y轴刻度，精确读取每个时段的具体订单量。

5. 适合决策支持: 交通管理部门可以据此合理调配运力资源，
   在高峰时段增加车辆供给。
""")

print("""
【热力图展示「区域间出行热度」的优势】

1. 矩阵展示: 热力图将起点-终点区域对以矩阵形式展示，
   可以同时呈现所有区域间的出行关系，信息密度高。

2. 颜色编码: 通过颜色的深浅直观反映出行热度，
   深色代表高频路线，浅色代表低频路线，一目了然。

3. 发现模式: 可以快速识别热门出行区域对和冷门区域对，
   发现城市出行的空间分布规律。

4. 对称性分析: 可以观察区域间出行的对称性，
   如A→B和B→A的出行量是否平衡，揭示通勤特征。

5. 区域聚类: 通过热力图的色块分布，可以发现某些区域间的
   出行关联性较强，为区域交通规划提供依据。

6. 异常检测: 快速发现异常热门或异常冷清的区域对，
   可能反映特殊事件或交通设施问题。
""")

print("\n" + "=" * 60)
print("分析完成！")
print("=" * 60)
