# 用 Git 在多台电脑上同步本项目

## 一、原理

- 代码放在 **GitHub / Gitee** 上（建议 **私有仓库**）
- 每台电脑：`git clone` 一次，之后 `git pull` / `git push` 同步
- **Cursor 账号**只负责登录；**项目内容**靠 Git

## 二、第一次（只在「当前这台」做一次）

### 1. 安装 Git

macOS 终端执行：`git --version`  
若没有：安装 Xcode Command Line Tools 或 `brew install git`

### 2. 配置身份（每台电脑各配一次）

```bash
git config --global user.name "你的名字"
git config --global user.email "你的邮箱"
```

### 3. 在 GitHub 建仓库

1. 打开 https://github.com/new  
2. Repository name：例如 `traffic-pinn`  
3. 选 **Private**（私有）  
4. **不要**勾选 “Add a README”（本地已有）  
5. 创建后记下地址，形如：`https://github.com/你的用户名/traffic-pinn.git`

### 4. 本机推送（在项目目录执行）

```bash
cd /Users/admin/Desktop/dynamic

git init
git add .
git status          # 确认没有 .venv、PDF、outputs
git commit -m "Initial commit: static UE + PINN scripts and route B docs"

git branch -M main
git remote add origin https://github.com/你的用户名/traffic-pinn.git
git push -u origin main
```

第一次 `git push` 会要求登录 GitHub：

- 推荐：**Personal Access Token (PAT)** 当密码  
  GitHub → Settings → Developer settings → Personal access tokens → 生成 `repo` 权限  
- 或使用 **GitHub CLI**：`brew install gh` → `gh auth login`

## 三、在「另一台电脑」上继续

```bash
git clone https://github.com/你的用户名/traffic-pinn.git
cd traffic-pinn

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 下载路网并生成数据（.tntp 未进仓库时）
python scripts/setup_sioux_falls.py --data-dir data/sioux_falls_demo --n-train 40 --n-val 8 --n-test 10
```

Cursor：**File → Open Folder** → 选 `traffic-pinn` 文件夹。

## 四、日常同步习惯

| 场景 | 命令 |
|------|------|
| 开始干活前（拉最新） | `git pull` |
| 改完一段可保存的进度 | `git add .` → `git commit -m "说明"` → `git push` |
| 看改了什么 | `git status` / `git diff` |

**建议**：每天结束或换电脑前 `push` 一次，避免只在一台机器上有代码。

## 五、不会上传的内容（见 .gitignore）

| 忽略项 | 原因 |
|--------|------|
| `.venv/` | 每台机器各自创建 |
| `outputs/`、`*.pt` | 训练产物大，可本地重训 |
| `*.tntp` | 可由脚本从网上下载 |
| 两本动态 PDF | 体积大，各电脑本地保留 |

论文 PDF 若需同步，可放网盘，或单独用 Git LFS（进阶）。

## 六、国内网络慢时

- 用 **Gitee** 代替 GitHub，步骤相同，把 `origin` 换成 Gitee 地址  
- 或 GitHub + 代理 / `gh` 登录

## 七、常见问题

**Q：`git push` 被拒绝？**  
先 `git pull --rebase origin main`，解决冲突后再 `push`。

**Q：两台都改了同一文件？**  
以一台为准，或手动合并后 commit。

**Q：误提交了 `.venv`？**  
```bash
git rm -r --cached .venv
git commit -m "Remove venv from tracking"
```
