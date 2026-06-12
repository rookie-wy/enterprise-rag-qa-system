# Dockerfile
FROM python:3.10-slim

WORKDIR /app

# 安装系统依赖（编译工具、PostgreSQL客户端库）
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# 复制依赖文件并安装 Python 包
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制项目所有代码（假设当前目录为项目根目录，包含所有 .py 文件、data/、index/ 等）
COPY . /app

# 暴露端口
EXPOSE 8000

# 启动脚本：先初始化数据库和索引（如果未初始化），再启动 API 服务
COPY docker-entrypoint.sh /docker-entrypoint.sh
RUN chmod +x /docker-entrypoint.sh
ENTRYPOINT ["/docker-entrypoint.sh"]