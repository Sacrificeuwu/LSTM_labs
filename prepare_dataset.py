import csv
import os
import re
from sklearn.model_selection import train_test_split
rows_save = []
def time_split_by_attacks(rows, train_frac=0.70, val_frac=0.15):
    attack_pos = [i for i, r in enumerate(rows) if r[-1] != 'R']
    n_atk = len(attack_pos)
    m_train = int(n_atk * train_frac)
    m_val   = int(n_atk * (train_frac + val_frac))

    train_end = attack_pos[m_train]   
    val_end   = attack_pos[m_val]

    return rows[:train_end], rows[train_end:val_end], rows[val_end:]
# with open('dataset/train_dos.csv', mode = 'w', newline='') as train_dos:
#     writer_train = csv.writer(train_dos)
#     with open('dataset/val_dos.csv', mode = 'w',newline='') as val_dos:
#         writer_val = csv.writer(val_dos)
#         with open('dataset/test_dos.csv', mode = 'w',newline='') as test_dos:
#             writer_test = csv.writer(test_dos)
#             with open ('dataset/DoS_dataset.csv', mode='r',newline='') as file:
#                 rows = list(csv.reader(file))
#             new_rows = []
#             prev_ts = None
#             for r in rows:
#                 ts  = float(r[0])
#                 dlc = int(r[2])
#                 if dlc < 8:
#                     r = r[:3 + dlc] + ['00'] * (8 - dlc) + r[3 + dlc:]
#                 dt = (ts - prev_ts) if prev_ts is not None else 0.0
#                 prev_ts = ts
#                 r.append(f"{dt:.6f}")
#                 new_rows.append(r)

#             train_rows, val_rows, test_rows = time_split_by_attacks(new_rows)

#             writer_train.writerows(train_rows)
#             writer_val.writerows(val_rows)
#             writer_test.writerows(test_rows)

#             for name, part in [('train', train_rows), ('val', val_rows), ('test', test_rows)]:
#                 atk = sum(1 for r in part if r[-1] != 'R')
#                 print(f"{name}: всего {len(part)}, атак {atk}")
# with open('dataset/train_fuzzy.csv', mode = 'w',newline='') as train_fuzzy:
#     writer_train = csv.writer(train_fuzzy)
#     with open('dataset/val_fuzzy.csv', mode = 'w',newline='') as val_fuzzy:
#         writer_val = csv.writer(val_fuzzy)
#         with open('dataset/test_fuzzy.csv', mode = 'w',newline='') as test_fuzzy:
#             writer_test = csv.writer(test_fuzzy)
#             with open ('dataset/Fuzzy_dataset.csv', mode='r',newline='') as file:
#                 rows = list(csv.reader(file))
#                 new_rows = []
#                 prev_ts = None
#             for r in rows:
#                     ts  = float(r[0])
#                     dlc = int(r[2])
#                     if dlc < 8:
#                         r = r[:3 + dlc] + ['00'] * (8 - dlc) + r[3 + dlc:]
#                     dt = (ts - prev_ts) if prev_ts is not None else 0.0
#                     prev_ts = ts
#                     r.append(f"{dt:.6f}")
#                     new_rows.append(r)

#             train_rows, val_rows, test_rows = time_split_by_attacks(new_rows)

#             writer_train.writerows(train_rows)
#             writer_val.writerows(val_rows)
#             writer_test.writerows(test_rows)
            
# with open('dataset/train_gear.csv', mode = 'w',newline='') as train_gear:
#     writer_train = csv.writer(train_gear)
#     with open('dataset/val_gear.csv', mode = 'w',newline='') as val_gear:
#         writer_val = csv.writer(val_gear)
#         with open('dataset/test_gear.csv', mode = 'w',newline='') as test_gear:
#             writer_test = csv.writer(test_gear)
#             with open ('dataset/gear_dataset.csv', mode='r',newline='') as file:
#                 rows = list(csv.reader(file))
#                 new_rows = []
#                 new_rows = []
#                 prev_ts = None
#             for r in rows:
#                     ts  = float(r[0])
#                     dlc = int(r[2])
#                     if dlc < 8:
#                         r = r[:3 + dlc] + ['00'] * (8 - dlc) + r[3 + dlc:]
#                     dt = (ts - prev_ts) if prev_ts is not None else 0.0
#                     prev_ts = ts
#                     r.append(f"{dt:.6f}")
#                     new_rows.append(r)
    
#             train_rows, val_rows, test_rows = time_split_by_attacks(new_rows)
    
#             writer_train.writerows(train_rows)
#             writer_val.writerows(val_rows)
#             writer_test.writerows(test_rows)
# with open('dataset/train_rpm.csv', mode = 'w',newline='') as train_RPM:
#     writer_train = csv.writer(train_RPM)
#     with open('dataset/val_rpm.csv', mode = 'w',newline='') as val_RPM:
#         writer_val = csv.writer(val_RPM)
#         with open('dataset/test_rpm.csv', mode = 'w',newline='') as test_RPM:
#             writer_test = csv.writer(test_RPM)
#             with open ('dataset/RPM_dataset.csv', mode='r',newline='') as file:
#                 rows = list(csv.reader(file))
#             new_rows = []
#             new_rows = []
#             prev_ts = None
#             for r in rows:
#                     ts  = float(r[0])
#                     dlc = int(r[2])
#                     if dlc < 8:
#                         r = r[:3 + dlc] + ['00'] * (8 - dlc) + r[3 + dlc:]
#                     dt = (ts - prev_ts) if prev_ts is not None else 0.0
#                     prev_ts = ts
#                     r.append(f"{dt:.6f}")
#                     new_rows.append(r)

#             train_rows, val_rows, test_rows = time_split_by_attacks(new_rows)

#             writer_train.writerows(train_rows)
#             writer_val.writerows(val_rows)
#             writer_test.writerows(test_rows)
# rows = []
with open('dataset/train_normal.csv', mode = 'w',newline='') as train_RPM:
    writer_train = csv.writer(train_RPM)
    with open('dataset/val_normal.csv', mode = 'w',newline='') as val_RPM:
        writer_val = csv.writer(val_RPM)
        with open('dataset/test_normal.csv', mode = 'w',newline='') as test_RPM:
            writer_test = csv.writer(test_RPM)
            with open('dataset/normal_run_data/normal_run_data.txt', mode='r') as f:
                rows = f.readlines()
                prev_ts = None
                new_result = []
                for line in rows:
                    tokens = re.findall(r'\b[0-9a-fA-F.]+\b', line)
                    new_result.append(tokens)
            new_rows = []
            new_rows = []
            prev_ts = None
            for r in new_result:
                    new_row = []
                    if (len(r)< 2):
                         continue
                    ts  = float(r[0])
                    dlc = int(r[3])
                    if dlc < 8:
                        r = r[:3 + dlc] + ['00'] * (8 - dlc) + r[3 + dlc:]
                    dt = (ts - prev_ts) if prev_ts is not None else 0.0
                    prev_ts = ts
                    r.append('R')
                    r.append(f"{dt:.6f}")
                    new_row = [x for i, x in enumerate(r) if i !=  2]
                    new_rows.append(new_row)

            train_rows, val_rows, test_rows = time_split_by_attacks(new_rows)

            writer_train.writerows(train_rows)
            writer_val.writerows(val_rows)
            writer_test.writerows(test_rows)