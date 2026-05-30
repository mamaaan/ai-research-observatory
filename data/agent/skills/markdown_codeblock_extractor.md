def extract_codeblocks(markdown_text):
    import re
    code_blocks = re.findall(r'```(.*?)```', markdown_text, re.DOTALL)
    return [block.strip() for block in code_blocks]