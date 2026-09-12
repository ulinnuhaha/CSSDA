import pandas as pd
import numpy as np
import random
from transformers import AutoTokenizer
import re
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import TensorDataset, DataLoader, RandomSampler

class Dataset():
    def __init__(self, model_name, train_data=None, test_data=None, num_classes=3, ratio=0.5, max_seq_length = 64, batch_size = 64, language= None, seed=42 ):
        
        self.seed_val = seed
        random.seed(self.seed_val)
        np.random.seed(self.seed_val)
        torch.manual_seed(self.seed_val)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.num_classes = num_classes
        self.ratio = ratio
        self.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self.language = language
        self.train_data = pd.read_csv(train_data)
        self.test_data = pd.read_csv(test_data)
        self.initialize()


    def remove_unnecessary_char(self, text):
        text=str(text)
        # define the url syntax
        url_regex = ('((www\.[^\s]+)|(https?://[^\s]+)|(http?://[^\s]+)||(http\S+))')
        # define the emoticon syntax
        emoticon_byte_regex = r'\s*(?:\\x[A-Fa-f0-9]{2})+'
        text = re.sub(url_regex, '', text) # Remove every url
        text = re.sub('@[\w\-]+', '', text) # Remove Mentions
        text = re.sub(r'\\n',' ', text) # Remove every '\n'
        text = re.sub('\\+', ' ', text)
        text = re.sub(emoticon_byte_regex, '', text) # Remove emoticon bytes
        text = re.sub('[^0-9a-zA-Z]', ' ', text) #Remove punctuation
        text= re.sub('\d+', '', text) #remove number
        text = re.sub(' +', ' ', text) # Remove extra spaces
        text = re.sub('\s+', ' ', text)
        return text
    
    #Functions required to convert examples into Dataloader
    def generate_data_loader(self, input_examples, label_masks, sampler=RandomSampler, for_train=False):

        examples = []
        if for_train:
            for index, ex in enumerate(input_examples):
                examples.append((ex, label_masks[index]))
        else:
            for index, ex in enumerate(input_examples):
                examples.append((ex, label_masks[index]))

        # Generate input examples to the Transformer
        input_ids = []
        input_mask_array = []
        label_mask_array = []
        label_id_array = []
        #print(examples[0])
        # Tokenization
        for (text, label_mask) in examples:
            #print(str(text[0]))
            encoded = self.tokenizer(str(text[0]), add_special_tokens=True, max_length= self.max_seq_length, padding="max_length", truncation=True) #self.tokenizer.encode
            #input_ids.append(encoded_sent)
            input_ids.append(encoded["input_ids"])
            label_id_array.append([text[1]])
            label_mask_array.append(label_mask)
        # Attention to token (to ignore padded input wordpieces)
        for sent in input_ids:
            att_mask = [int(token_id > 0) for token_id in sent]
            input_mask_array.append(att_mask)
        # Convertion to Tensor
        input_ids = torch.tensor(input_ids)
        input_mask_array = torch.tensor(input_mask_array)
        label_id_array = torch.tensor(label_id_array, dtype=torch.long)
        label_mask_array = torch.tensor(label_mask_array)

        # Building the TensorDataset
        dataset = TensorDataset(input_ids, input_mask_array, label_id_array, label_mask_array)
        # Building the DataLoader

        if for_train:
            ws = sampler
            #print(ws)
        else:
            #print(sampler)
            ws = sampler(dataset)

        return DataLoader(
                    dataset,  # The training samples.
                    sampler = ws,
                    pin_memory=True,
                    batch_size = self.batch_size) # Trains with this batch size.

    # make a balanced sampling DataLoader with a imbalanced dataset
    def make_weights_for_balanced_classes(self, text, nclasses):
        count = [0] * nclasses
        for item in text:
            #print(item)
            count[item] += 1
        #print(count)
        weight_per_class = [0.] * nclasses
        N = float(sum(count))
        for i in range(nclasses):
            weight_per_class[i] = N/float(count[i])
        #print(weight_per_class)
        weight = [0] * len(text)
        #print(weight)
        for idx, val in enumerate(text):
            weight[idx] = weight_per_class[val]
        #print(weight)
        return weight

    def initialize(self):

        # Seperate samples based on its labels for Trainin data
        for i in range(self.num_classes):
            setattr(self, f"lab_{i}", self.train_data.loc[self.train_data['label'] == i])
        
        ### Set the ratio of Labeled data in training data
        # Set the ratio based on the desire from 0.25, 0.5, 0.75
        '''
        lab_data=pd.concat([self.lab_0[:round(len(self.lab_0)*self.ratio)],
                    self.lab_1[:round(len(self.lab_1)*self.ratio)],
                    self.lab_2[:round(len(self.lab_2)*self.ratio)]])
        '''
        
        lab_data = pd.concat([
                    getattr(self, f"lab_{i}")[:round(len(getattr(self, f"lab_{i}")) * self.ratio)]
                    for i in range(self.num_classes)
                ])
        
        ### Set the ratio of UnLabeled data in training data
        # Set the Un-labeled data
        
        unlab_data = pd.concat([
                    getattr(self, f"lab_{i}")[round(len(getattr(self, f"lab_{i}")) * self.ratio):]
                    for i in range(self.num_classes)
                ])

        unlab_data = unlab_data.sample(frac=1).reset_index(drop=True)

        # Apply the pre-processing text to all data
        lab_data['norm_text']= lab_data['norm_text'].apply(self.remove_unnecessary_char)
        unlab_data['norm_text']= unlab_data['norm_text'].apply(self.remove_unnecessary_char)
        self.test_data['norm_text']= self.test_data['norm_text'].apply(self.remove_unnecessary_char)

        #### Normalize Slang words
        if self.language == 'indonesia':
            file2 = 'https://raw.githubusercontent.com/okkyibrohim/id-multi-label-hate-speech-and-abusive-language-detection/master/new_kamusalay.csv'
            alay_dict = pd.read_csv(file2, encoding='latin-1', header=None)
            alay_dict = alay_dict.rename(columns={0: 'original',
                                                1: 'replacement'})
            #Normalization
            alay_dict_map = dict(zip(alay_dict['original'], alay_dict['replacement']))
            #alay_dict_map

            def normalize_alay(text):
                return ' '.join([alay_dict_map[word] if word in alay_dict_map else word for word in text.split(' ')])


            # Apply the normalization to all data
            lab_data['norm_text'] = lab_data['norm_text'].apply(normalize_alay)
            unlab_data['norm_text'] = unlab_data['norm_text'].apply(normalize_alay)
            self.test_data['norm_text'] = self.test_data['norm_text'].apply(normalize_alay)

        ### ---Split the dataset---
        
        x_train, x_val, y_train, y_val = train_test_split(lab_data['norm_text'],lab_data['label'],
                                                            test_size=0.15,\
                                                            random_state=42,\
                                                            stratify = lab_data['label'])
        #  Set the training data

        # get only sentence inputs and labels
        train_labeled_examples = pd.concat({'norm_text': x_train, 'label': y_train}, axis=1)
        # Combine the labeled and unlabeled examples
        combined_train_examples = pd.concat([train_labeled_examples, unlab_data])
        #The labeled (train) data is assigned with a mask set to one (True))
        train_label_masks = np.ones(len(x_train), dtype=bool)
        # set the mask of unlab data with zeros (False)
        tmp_masks = np.zeros(len(unlab_data), dtype=bool)
        # concatenate training data masks (labeled & unlabeled)
        train_label_masks = np.concatenate([train_label_masks,tmp_masks])
        # # get only sentence inputs and labels for training data
        train_examples=combined_train_examples[["norm_text", "label"]].to_numpy()
        train_examples=train_examples.tolist()

        # Set Dataloader sampler for imbalanced data in training samples
        weights = self.make_weights_for_balanced_classes(combined_train_examples["label"].array, self.num_classes)
        weights = torch.DoubleTensor(weights)
        sampler = torch.utils.data.sampler.WeightedRandomSampler(weights, len(weights))

        #------- Set Training data into Dataloader form -------#
        train_dataloader=self.generate_data_loader(train_examples, train_label_masks, sampler=sampler, for_train=True)

        #------- Set Validation data into Dataloader form -------#
        # get only sentence inputs and labels
        val_labeled_examples=pd.concat({'norm_text': x_val, 'label': y_val}, axis=1).to_numpy()
        # convert data to list
        val_labeled_examples=val_labeled_examples.tolist()
        # set the mask of labeled data with one (True)
        val_label_masks = np.ones(len(val_labeled_examples), dtype=bool)
        val_dataloader = self.generate_data_loader(val_labeled_examples, val_label_masks, sampler=RandomSampler)

        #------- Set Testing data into Dataloader form -------#
        #get only sentence inputs and labels
        test_examples=self.test_data[['norm_text','label']].to_numpy()
        # convert data to list
        test_examples=test_examples.tolist()
        #The labeled (test) data is assigned with a mask set to True
        test_label_masks = np.ones(len(test_examples), dtype=bool)
        test_dataloader = self.generate_data_loader(test_examples, test_label_masks, sampler=RandomSampler)

        #------ Labeled and Unlabeled Dataloaders for Training samples ------- #
        num_labeled = len(x_train)

        labeled_train = train_examples[:num_labeled]
        unlabeled_train = train_examples[num_labeled:]

        labeled_train_dataloader = self.generate_data_loader(
            labeled_train,
            train_label_masks[:num_labeled],
            sampler=RandomSampler
        )

        unlabeled_train_dataloader = self.generate_data_loader(
            unlabeled_train,
            tmp_masks,
            sampler=RandomSampler
        )


        return train_dataloader, val_dataloader, test_dataloader, labeled_train_dataloader, unlabeled_train_dataloader
