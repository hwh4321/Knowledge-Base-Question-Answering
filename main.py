#!/usr/bin/env python
"""本地知识库问答系统 - 命令行界面

使用方式:
    python main.py                    # 交互式问答
    python main.py --rebuild          # 重新构建向量库后进入交互问答
    python main.py "什么是RAG?"       # 单次问答
"""

import argparse
from qa_chain import init_rag_chain


def interactive_mode(chain):
    print("\n" + "=" * 50)
    print("本地知识库问答系统 (输入 'exit' 或 'quit' 退出)")
    print("=" * 50)
    while True:
        try:
            question = input("\n❓ 请输入问题: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见!")
            break
        if question.lower() in ("exit", "quit", "q"):
            print("再见!")
            break
        if not question:
            continue
        print("\n🤔 思考中...")
        print(f"\n💡 答案: {chain.invoke({'input': question})}")


def main():
    parser = argparse.ArgumentParser(description="本地知识库问答系统")
    parser.add_argument("question", nargs="?", default=None, help="直接提问 (不进入交互模式)")
    parser.add_argument("--rebuild", action="store_true", help="重新构建向量库")
    args = parser.parse_args()

    chain = init_rag_chain(rebuild=args.rebuild)

    if args.question:
        print(f"答案: {chain.invoke({'input': args.question})}")
    else:
        interactive_mode(chain)


if __name__ == "__main__":
    main()
