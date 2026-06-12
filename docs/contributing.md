# 贡献指南

我们非常欢迎并感谢您对 `sk_nbp` 项目的贡献！本指南旨在帮助您顺利地参与到项目中来。

## 目录
- [行为准则](#行为准则)
- [如何贡献](#如何贡献)
  - [报告 Bug](#报告-bug)
  - [提出功能建议](#提出功能建议)
  - [贡献代码](#贡献代码)
- [开发环境设置](#开发环境设置)
- [开发流程](#开发流程)
  - [测试驱动开发 (TDD)](#测试驱动开发-tdd)
  - [编码规范](#编码规范)
- [Pull Request (PR) 流程](#pull-request-pr-流程)

---

## 行为准则
为 fostering 一个开放和热情的环境，我们采用了贡献者契约作为本项目的行为准则，并希望所有贡献者都能遵守。请花时间阅读全文，以了解哪些行为是不可接受的。

---

## 如何贡献

### 报告 Bug
如果您发现了 Bug，请在 GitHub Issues 中创建一个新的 issue。请尽可能详细地描述问题，包括：
- 您使用的操作系统和 Python 版本。
- 复现 Bug 的详细步骤。
- 您期望发生什么，以及实际发生了什么。
- 相关的错误日志或堆栈跟踪。

### 提出功能建议
我们欢迎任何关于新功能或改进的建议。请在 GitHub Issues 中创建一个新的 issue，并详细描述：
- 您希望解决的问题。
- 您建议的解决方案。
- 如果可能，提供一些关于该功能如何工作的代码示例或伪代码。

### 贡献代码
我们对代码贡献表示最诚挚的感谢。如果您希望贡献代码，请遵循下面的开发流程。

---

## 开发环境设置

1.  **Fork & Clone**
    - 首先，在 GitHub 上 Fork `sk_nbp` 的主仓库。
    - 然后，将您的 fork 克隆到本地：
      ```bash
      git clone https://github.com/YourUsername/sk_nbp.git
      cd sk_nbp
      ```

2.  **创建并激活虚拟环境**
    - 强烈建议使用虚拟环境（如 `venv`）来管理依赖，以避免与系统Python环境冲突。
      ```bash
      python -m venv .venv
      source .venv/bin/activate
      ```

3.  **安装依赖**
    - 安装核心依赖和开发依赖：
      ```bash
      pip install -r requirements.txt pytest pytest-cov black flake8
      ```
    - 如果您需要开发与 BART 相关的功能，还需安装 `bartz`：
      ```bash
      pip install bartz
      ```

---

## 开发流程

我们遵循严格的测试驱动开发（TDD）流程和 Scikit-learn 的 API 规范。

### 测试驱动开发 (TDD)
这是一个强制性的开发模式，**严禁在没有测试的情况下实现新功能**。
1.  **编写测试优先**: 在编写任何实现代码之前，请先为您要添加的功能或修复的 Bug 编写一个（或多个）单元测试。这个测试在初始阶段应该是失败的。
2.  **编写实现代码**: 编写最少的代码，刚好让您的测试通过。
3.  **重构**: 在测试的保护下，您可以安全地重构和优化您的代码。

### 编码规范
- **代码风格**:
  - 所有代码必须遵循 **PEP 8** 规范。我们使用 `black` 进行自动格式化，使用 `flake8` 进行风格检查。
  - 遵循项目现有的代码风格和命名约定。
- **类型注解**:
  - 所有新的函数和方法签名都必须包含类型注解。
- **文档注释**:
  - 为所有公开的类、方法和函数编写清晰的Numpy风格的 docstring。注释应解释“为什么”这样做，而不仅仅是“做什么”。
- **Scikit-learn 兼容性**:
  - 所有自定义的预处理器或模型都必须**严格遵循** Scikit-learn API 规范。新的组件必须通过 `sklearn.utils.estimator_checks.check_estimator` 的检查。
  - **核心规则摘要**:
    1.  **`__init__` 纯净**: 构造函数 **严禁** 任何逻辑或验证，只能将参数赋值给 `self`。
    2.  **`fit()` 职责**: 所有验证、计算和模型训练都 **必须** 在 `fit()` 方法中完成。
    3.  **拟合属性**: 在 `fit()` 中学到的属性 **必须** 以 `_` 结尾 (e.g., `self.classes_`)。
    4.  **输入验证**: 在 `fit` 或 `transform` 的开头使用 `check_X_y` 或 `check_array` 等工具。
    5.  **Transformer API**: 所有 Transformer **必须** 实现 `get_feature_names_out()`。

### 运行测试
在提交代码前，请确保所有测试都已通过。

- **运行所有测试**:
  ```bash
  python -m pytest tests/ -v
  ```
- **运行特定文件**:
  ```bash
- python -m pytest tests/test_your_component.py -v
  ```

---

## Pull Request (PR) 流程

1.  **创建分支**: 从 `main` 分支创建一个新的 feature 分支：
    ```bash
    git checkout -b feature/your-awesome-feature
    ```

2.  **提交您的更改**:
    - 遵循 TDD 流程进行开发。
    - 确保您的代码通过了所有测试。
    - 提交信息应清晰明了，描述您所做的更改。

3.  **更新文档**:
    - 如果您添加了新功能或更改了现有 API，请务必更新 `docs/user_guide.md` 和 `docs/api_reference.md`。

4.  **发起 Pull Request**:
    - 将您的 feature 分支推送到您在 GitHub 上的 fork。
    - 从您的 feature 分支向主仓库的 `main` 分支发起一个 Pull Request。
    - 在 PR 描述中，清晰地说明此 PR 的目的和所做的更改，并链接到相关的 issue (如果适用)。

5.  **代码审查**:
    - 您的 PR 将被审查。请准备好根据审查意见进行修改。
    - 一旦审查通过且所有检查都成功，您的代码将被合并。

感谢您的贡献！
