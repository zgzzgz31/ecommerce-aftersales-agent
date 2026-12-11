"""初始化数据库脚本"""
import pymysql
import sys
import io

# 设置输出编码为 UTF-8
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# 数据库连接配置
config = {
    'host': 'localhost',
    'port': 3306,
    'user': 'root',
    'password': '123456',
    'charset': 'utf8mb4'
}

try:
    # 1. 连接 MySQL（不指定数据库）
    conn = pymysql.connect(**config)
    cursor = conn.cursor()
    print("✓ 成功连接到 MySQL")

    # 2. 创建数据库
    cursor.execute("CREATE DATABASE IF NOT EXISTS mewhelp_db CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
    print("✓ 数据库 mewhelp_db 已创建")

    # 3. 创建用户（如果不存在）
    try:
        cursor.execute("CREATE USER IF NOT EXISTS 'mewhelp_user'@'localhost' IDENTIFIED BY 'mewhelp_pass'")
        print("✓ 用户 mewhelp_user 已创建")
    except:
        print("✓ 用户 mewhelp_user 已存在")

    # 4. 授权
    cursor.execute("GRANT ALL PRIVILEGES ON mewhelp_db.* TO 'mewhelp_user'@'localhost'")
    cursor.execute("FLUSH PRIVILEGES")
    print("✓ 权限已授予")

    conn.commit()
    cursor.close()
    conn.close()

    # 5. 使用新用户连接并创建表
    conn = pymysql.connect(host='localhost', port=3306, user='mewhelp_user',
                           password='mewhelp_pass', database='mewhelp_db', charset='utf8mb4')
    cursor = conn.cursor()
    print("✓ 使用 mewhelp_user 连接成功")

    # 6. 读取并执行 SQL 脚本
    with open('scripts/init.sql', 'r', encoding='utf-8') as f:
        sql_script = f.read()

    # 分割并执行每条 SQL 语句
    statements = [s.strip() for s in sql_script.split(';') if s.strip()]
    for stmt in statements:
        if stmt:
            cursor.execute(stmt)

    conn.commit()
    print("✓ 表结构和测试数据已导入")

    # 7. 验证
    cursor.execute("SHOW TABLES")
    tables = [row[0] for row in cursor.fetchall()]
    print(f"✓ 已创建表: {', '.join(tables)}")

    cursor.execute("SELECT COUNT(*) FROM faq")
    faq_count = cursor.fetchone()[0]
    print(f"✓ FAQ 测试数据: {faq_count} 条")

    cursor.close()
    conn.close()

    print("\n✅ 数据库初始化完成！")
    sys.exit(0)

except Exception as e:
    print(f"\n❌ 错误: {e}")
    sys.exit(1)
