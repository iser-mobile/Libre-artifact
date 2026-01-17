# hyper parameters
# ORFTree building
MAX_TREE_DEPTH = 25
MIN_TREE_NODES = 15
MAX_TREE_NODES = 5000
MAX_RELATIVE_LEN = 10
TREE_EMBEDDING_SIM_THRESHOLD = 0.85
LIBRARY_CHECKING_MATCHED_PAIRS = 20
ALPHA = 0.3

# treeLSTM model
# MODEL_DIR = "./model/treelstm_h_InfoNCE_dim64_relative_positioning_inline_gate_deps.pt"
# MODEL_DIR = "./model/adaptive_inlined_invariant_model_training_on_new_generated_dataset_dim64.pt"
MODEL_DIR = "./model/original_treelstm_training_on_3.2w_samples_dim64.pt"

MODEL_SAVE_PATH = "./model/"

# enable retraining
RETRAINING = False
CHECKPOINT_PATH = './model/adaptive_inlined_invariant_model_training_on_new_generated_dataset_dim64.pt'

# DS1
# TPL_DB_DIR = "./embeddings/DS1_inlined_invariant_ORFTree_embedding_dim64_newDS_v2.db"
TPL_DB_DIR = "./embeddings/DS1_original_ORFTree_embedding_dim64_min10.db"

# DS2
# TPL_DB_DIR = "./embeddings/DS2_original_ORFTree_embedding_dim64.db"

# DS3  
# TPL_DB_DIR = "./embeddings/DS3_ORFTree_embedding_dim64.db" 

# DS4  
# TPL_DB_DIR = "./embeddings/DS4_ORFTree_embedding_dim64.db" 

# DS5
# TPL_DB_DIR = "./embeddings/DS5_efficiency_28k.db"


# training
TREE_VOCAB_EMBEDDING_DIM = 64


HIDDEN_DIM = 64
BATCH_SIZE = 1024
EPOCHS = 8