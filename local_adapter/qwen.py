import os
from transformers import AutoTokenizer, AutoModelForCausalLM
import argparse
# python local_adapter/qwen.py --output_dir ./qwen2.5-0.5b-instruct --create_dir
def download_qwen2_5_instruct(output_dir=None):
    """
    下载Qwen2.5-3B-Instruct模型
    
    Args:
        output_dir: 模型保存目录，如果不指定则使用默认缓存目录
    """
    # 模型名称
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    
    print(f"开始下载模型: {model_name}")
    print(f"保存目录: {'默认缓存目录' if output_dir is None else output_dir}")
    
    try:
        # 下载分词器
        print("\n正在下载分词器...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            cache_dir=output_dir
        )
        print("分词器下载完成!")
        
        # 下载模型
        print("\n正在下载模型...")
        print("注意：这可能需要一些时间，取决于您的网络速度")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            cache_dir=output_dir,
            torch_dtype="auto",  # 自动选择适当的数据类型
            low_cpu_mem_usage=True  # 低内存加载
        )
        print("模型下载完成!")
        
        # 如果指定了输出目录，保存模型
        if output_dir:
            print(f"\n正在保存模型到 {output_dir}...")
            tokenizer.save_pretrained(output_dir)
            model.save_pretrained(output_dir)
            print("模型保存完成!")
        
        print("\n🎉 所有下载任务已完成！")
        
    except Exception as e:
        print(f"\n❌ 下载过程中出错: {e}")
        print("请检查您的网络连接或Hugging Face访问权限")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="下载Qwen2.5-3B-Instruct模型")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="模型保存目录，默认为transformers默认缓存目录")
    parser.add_argument("--create_dir", action="store_true",
                        help="如果指定的输出目录不存在，自动创建")
    
    args = parser.parse_args()
    
    # 如果指定了输出目录且需要创建
    if args.output_dir and args.create_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        print(f"已创建目录: {args.output_dir}")
    
    download_qwen2_5_instruct(args.output_dir)