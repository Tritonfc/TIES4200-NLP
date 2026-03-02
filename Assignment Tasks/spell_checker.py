
import xml.etree.ElementTree as ET




def load_finnish_dictionary(file_path:str)->str:
    with open(file_path, "r") as file:
        content = file.read()
        return content
    


finnish_dict = load_finnish_dictionary("finnish_dictionary.xml")


def load_finnish_words(finnish_dict)->list[str]:
    words = []
    root = ET.fromstring(finnish_dict)
    for log_element in root.findall('.//form'):
        words.append(log_element.text)
        
    return words


finnish_words = load_finnish_words(finnish_dict)

    
    
def minimum_edit_distance(s1, s2):
    m = len(s1)
    n = len(s2)

    # Create a table to store results of subproblems
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    # Fill the known entries in dp[][]
    # If one string is empty, then answer
    # is length of the other string
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    # Fill the rest of dp[][]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i][j - 1], dp[i - 1][j], dp[i - 1][j - 1])

    return dp[m][n]


def check_word_spelling(misspelt_word:str, finnish_words:list[str],maximum_distance = 3,)->list[str]:
    suggestions = {}
    
    if misspelt_word in finnish_words:
        print("You spelt the word correctly")
        return []
    
    for word in finnish_words:
        len_diff = abs(len(misspelt_word) - len(word))
        if len_diff > maximum_distance:
            continue
        
        min_dis = minimum_edit_distance(misspelt_word,word)
        
        if min_dis <= maximum_distance:
            if min_dis not in suggestions:
                suggestions[min_dis] = []
            suggestions[min_dis].append(word)
            
    sorted_suggestions = [v for k, v in sorted(suggestions.items(), key=lambda item: item[0])]
            
    print("You spelt the word incorrectly. Here are some suggestions below:")
    return sorted_suggestions

        
        
    

if __name__ == "__main__":
    word_suggestions = check_word_spelling("syöda",finnish_words)
    print(word_suggestions)


   