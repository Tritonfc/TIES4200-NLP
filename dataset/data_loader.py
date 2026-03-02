from pathlib import Path
import pandas as pd
from pandas import DataFrame



class DataLoader:
    def __init__(self) -> None:
          self.data_dir = Path(__file__).parent
          
          
    def load_chat_data(self)->DataFrame:
        data_path = self.data_dir / 'finchat_chat_conversations.csv'
        return pd.read_csv(data_path)
        
        