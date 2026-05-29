def solve(input_data: str) -> str:
    matrix = [list(map(int, row.split())) for row in input_data.split('\n')]
    max_len = max(len(row) for row in matrix)
    transposed = [' '.join(map(str, [row[i] for row in matrix if i < len(row)])) for i in range(max_len)]
    return '\n'.join(transposed)
