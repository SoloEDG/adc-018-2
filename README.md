# 双边质量匹配学习台

输入两组加权嵌入，计算双边总质量相同的连续概率耦合。成本为嵌入平方距离乘正尺度，熵正则约定为每条边质量乘其自然对数减质量。学习器根据最优耦合学习一个成本尺度，使用带动量的更新。数据并行进程负责不同完整问题。

需要 Python 3.9+、C++20 和 Make，无第三方运行时依赖。本机验证为 Mac16,10 ARM64、16 GiB。ASan 使用可加载动态运行库的 Python 3.11。

```sh
make check
make bench
make sanitize
python3 masslab.py fixture > demo.ndjson
python3 masslab.py solve demo.ndjson --chunk 1
python3 masslab.py report demo.ndjson
python3 masslab.py train demo.ndjson --workers 2 --save model.json
python3 masslab.py train demo.ndjson --model model.json
python3 masslab.py import hierarchy.ndjson --out flat.ndjson
python3 masslab.py htrain hierarchy.ndjson --workers 2 --save model.json
```

每行严格 JSON 对象，字段为 id、x、y、a、b、epsilon。x 和 y 为同维有限实数矩阵。a、b 为严格正有限质量向量，总质量相同。epsilon 为正正则强度。行必须以换行结束，UTF-8 字节可任意分块，重复对象键报错。求解输出质量矩阵、正则目标、势、残差和收敛状态。未收敛结果可诊断，不能用于训练。基线限制为完整稠密成本和正质量边际。

## 分层测度导入

同一测度片段被多个群组引用时，无需逐行复制叶点。分层文档仍是每行一个严格 JSON 对象、以换行结束，支持任意 UTF-8 字节切分；文档完整确认前不发布任何问题，嵌套尾部截断直接失败。

- `{"type":"leaf","name":"片","leaves":[{"id":"叶身份","point":[...]}]}` 声明命名叶片段。叶身份全局有效：只有完全相同的 id 才合并；坐标相同、身份不同的叶点始终保持独立。同一 id 出现在不同片段且坐标冲突时报错。
- `{"type":"group","name":"群","items":[{"ref":"片","share":2.0}]}` 声明命名群组。share 为非负有限数，只决定群组内部的相对份额；子项（叶片段或群组）内部先保持自身相对质量，群组的绝对总量由父项指向它的份额决定。空群组和零份额合法，但承载不了质量，若导致问题某一侧为空或总质量流失则拒绝发布。
- `{"type":"problem","id":"问题","x_ref":"根","x_mass":1.0,"y_ref":"根","y_mass":1.0,"epsilon":0.3}` 用两个根引用和各自的对外总权重声明一个完整问题。

引用可以指向尚未到达的声明。文档结束时统一解决引用，未定义引用、引用循环、同名声明冲突都会报错且不发布任何问题，因此未完整声明永远不会进入学习。每个引用独立形成一份质量贡献；多份贡献仅在叶身份相同时累加，其余各自独立。

`import` 把完整问题展开成基线扁平记录（id、x、y、a、b、epsilon），可直接交给 solve/train/report；`htrain` 在同一进程内完成解析、展开和正常训练入口，结果与先显式展开再训练逐字段一致（数值一致到 1e-8）。两个已完整叶片段各被同一根群组引用一次的展开，三轮中位耗时不超过 0.01 毫秒；解析与训练耗时、驻留内存由 `make bench` 单独报告。
