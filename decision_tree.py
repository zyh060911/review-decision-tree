"""从课程 Apache-2.0 工程摘录决策树函数；算法保持不变。
来源：https://relumeow.top/AIIntroduceCourse/ch5-ml/
2026-12-08 修改：独立模块化，仅保留 gini、fit_tree、tree_predict。
"""
from collections import Counter

def gini(labels):
    return 1 - sum((n / len(labels)) ** 2 for n in Counter(labels).values())


def fit_tree(rows, features, depth):
    # 每条 rows 记录包含特征字典和情绪标签。叶节点输出多数类。
    counts = Counter(label for _, label in rows)
    majority = max(sorted(counts), key=counts.get)
    node = {"label": majority, "count": len(rows)}
    if depth == 0 or len(counts) == 1:
        return node
    parent = gini([label for _, label in rows])
    best = 1e-12
    for word in features:
        yes = [(x, label) for x, label in rows if x.get(word, 0) > 0]
        no = [(x, label) for x, label in rows if x.get(word, 0) == 0]
        if not yes or not no:
            continue
        remaining = sum(len(group) * gini([label for _, label in group])
                        for group in (yes, no)) / len(rows)
        gain = parent - remaining
        if gain > best:
            best, split = gain, (word, yes, no)
    if best > 1e-12:
        word, yes, no = split
        node.update(word=word, gain=best, yes=fit_tree(yes, features, depth - 1),
                    no=fit_tree(no, features, depth - 1))
    return node


def tree_predict(node, words):
    path = []
    while "word" in node:
        word = node["word"]
        branch = "yes" if words.get(word, 0) > 0 else "no"
        path.append((word, branch))
        node = node[branch]
    return node["label"], path


