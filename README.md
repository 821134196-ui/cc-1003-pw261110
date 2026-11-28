# 递归关系求值器（支持循环、多路径与增量增删）

一个正 Datalog 风格的递归关系求值器。图上**允许循环和多条路径**，边可以
成批地交错添加/删除；增量引擎在每个批次后输出更新量，并用每轮**从头计算**
的结果核对收敛情况与传播范围。

## 要解决的两个难点

1. **多路径**：删掉一条边不能把受影响节点一股脑删掉——它们可能还有另一条
   路径支撑。
2. **循环**：循环里的事实互相引用，但不能仅凭"互相引用"就永久保存已经失去
   外部来源（EDB）的事实，否则会产生僵尸事实。

## 算法：DRed（Delete & Re-derive）+ 支撑计数

为每个 IDB 事实维护**支撑推导计数** `counts[fact]`：有多少条去重后的规则体
grounding（变量绑定）能推出它。事实存活当且仅当计数 > 0。每个批次分三阶段：

1. **删除阶段（over-delete）**
   每轮基于轮次开始时的库快照枚举所有用到被删事实的 grounding，先收集全部
   计数扣减、枚举完再统一落库。凡是有 grounding 失效的派生事实都先**过度
   删除**（即使还有别的支撑、甚至自支撑），交给下一阶段裁决。
   - 用轮次快照而非实时库：同轮多删除之间的依赖仍可见，跨轮已删事实则被
     逐层拆净。
   - "计数归零才删"在循环下会漏掉自支撑 grounding，因此采用经典 DRed 的
     无条件过度删除。

2. **重推导阶段（re-derive）**
   把所有过度删除事实作为候选放回，从**非候选的存活事实**出发做可溯源闭包：
   只有存在一条规则体全部由已溯源事实构成的 grounding 的候选才能救回。
   - 多路径：失去一条路径的事实被另一条仍存在的路径救回。
   - 循环：失去全部外部来源的候选 SCC（含跨谓词循环）进不了闭包，被整组
     淘汰——不会被彼此"救回"。
   救回的事实一次性重建准确的支撑计数。

3. **插入阶段（半朴素传播）**
   新事实按轮向上传播，按 `(规则, grounding_key)` 阶段级全局去重后累加支撑
   计数，直到固定点。"事实是否已存在"以轮次快照为准，避免本轮新事实被
   重复计数。

## 核对机制（`verify.py`）

每个批次后做三重核对：

- **等价性**：增量引擎的完整事实库与 `naive_eval` 半朴素从头计算结果逐事实
  一致，并自检支撑计数（存活事实计数为正、计数只挂在存活事实上）。fuzz 中
  还把每个计数与独立全枚举的 grounding 数精确比对。
- **可溯源性（无僵尸）**：丢掉所有 IDB、只留 EDB 从头求值，推不出却残留的
  IDB 事实即为僵尸。
- **传播范围（影响锥）**：两版固定点之间 IDB 的真实增/删集合，必须等于引擎
  报告的净更新量。

## 模块

| 文件 | 职责 |
| --- | --- |
| `recursive_eval/rules.py` | 变量/原子/规则、规则体连接与 grounding 枚举（全量 + pinned） |
| `recursive_eval/naive.py` | 半朴素从头求值器（对照预言机） |
| `recursive_eval/dred.py` | DRed 增量引擎：删除/重推导/插入三阶段、支撑计数、收敛轮数、影响锥 |
| `recursive_eval/verify.py` | 等价性、可溯源性、影响锥核对 |
| `recursive_eval/demo.py` | 四个演示场景 + 随机 fuzz |
| `recursive_eval/test_recursive_eval.py` | unittest 测试套件 |

## 运行

```bash
# 演示：多路径删边、循环失源、交错批次、300 轮随机 fuzz
python3 -m recursive_eval.demo

# 单元测试（含 60 轮 fuzz）
python3 -m unittest recursive_eval.test_recursive_eval -v
```

## 示例规则

```python
X, Y, Z = Var("X"), Var("Y"), Var("Z")
rules = [
    Rule.make(Atom.make("reach", X, Y), [Atom.make("edge", X, Y)]),
    Rule.make(Atom.make("reach", X, Z),
              [Atom.make("edge", X, Y), Atom.make("reach", Y, Z)]),
]
engine = DRedEngine(rules, edb={"edge": {("a", "b"), ("b", "d")}})
result = engine.apply_batch(deletes=[("edge", ("a", "b"))])
print(result.summary())
assert_equivalent(engine, rules)      # 与从头计算一致
well_founded(engine, rules)           # 无循环僵尸事实
```

## 语义约定

- 同一批次内对同一事实又增又删按**集合净变化**抵消，批次顺序不影响最终结果。
- 规则必须安全（头变量都在规则体出现）；不含否定与聚合，但允许任意递归与
  循环、多个递归谓词互相引用。
