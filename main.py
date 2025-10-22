import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from collections import Counter
import json
import re
from typing import List, Tuple, Dict
from sklearn.metrics import classification_report, f1_score
import os
from tqdm import tqdm


# ============================================================================
# 1. УЛУЧШЕННАЯ ПОДГОТОВКА ДАННЫХ
# ============================================================================

class ImprovedTokenizer:
    """Улучшенный токенизатор с правильной обработкой пунктуации"""

    @staticmethod
    def tokenize(text: str) -> List[Tuple[str, int, int]]:
        """Возвращает список (токен, start_pos, end_pos)"""
        tokens = []
        # Разбиваем по пробелам и пунктуации, сохраняя позиции
        pattern = r'\S+'
        for match in re.finditer(pattern, text):
            token = match.group()
            start = match.start()
            end = match.end()

            # Дополнительно разделяем пунктуацию
            if len(token) > 1:
                # Обрабатываем пунктуацию в конце
                punct_match = re.match(r'(.*?)([.,!?;:]+)$', token)
                if punct_match:
                    word, punct = punct_match.groups()
                    if word:
                        tokens.append((word, start, start + len(word)))
                    tokens.append((punct, start + len(word), end))
                    continue

                # Обрабатываем пунктуацию в начале
                punct_match = re.match(r'^([.,!?;:]+)(.*)', token)
                if punct_match:
                    punct, word = punct_match.groups()
                    tokens.append((punct, start, start + len(punct)))
                    if word:
                        tokens.append((word, start + len(punct), end))
                    continue

            tokens.append((token, start, end))

        return tokens


class NERELDataLoader:
    """Улучшенный загрузчик данных NEREL"""

    def __init__(self):
        self.tokenizer = ImprovedTokenizer()

    def parse_entity_positions(self, pos_string: str) -> List[Tuple[int, int]]:
        """
        Парсит позиции entities, включая разрывные
        Например: "564 569;576 589" -> [(564, 569), (576, 589)]
        """
        ranges = []
        try:
            # Разделяем по точке с запятой для разрывных сущностей
            if ';' in pos_string:
                parts = pos_string.replace(';', ' ').split()
                # Группируем по парам
                for i in range(0, len(parts) - 1, 2):
                    start = int(parts[i])
                    end = int(parts[i + 1])
                    ranges.append((start, end))
            else:
                # Простой случай: "start end"
                parts = pos_string.split()
                if len(parts) >= 2:
                    start = int(parts[0])
                    end = int(parts[1])
                    ranges.append((start, end))
        except (ValueError, IndexError):
            pass

        return ranges

    def load_data(self, filepath: str) -> List[Tuple[List[str], List[str]]]:
        """Загрузка данных из JSON файла NEREL"""
        data = []
        skipped = 0
        total_lines = 0

        print(f"Загрузка {filepath}...")

        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    total_lines += 1
                    line = line.strip()
                    if not line:
                        continue

                    try:
                        item = json.loads(line)
                        text = item.get('text', '')
                        if not text or len(text) > 10000:  # Пропускаем слишком длинные тексты
                            skipped += 1
                            continue

                        # Улучшенная токенизация
                        token_data = self.tokenizer.tokenize(text)
                        if not token_data:
                            skipped += 1
                            continue

                        tokens = [t[0] for t in token_data]
                        token_positions = [(t[1], t[2]) for t in token_data]

                        # Создаем BIO-разметку
                        tags = ['O'] * len(tokens)

                        # Обрабатываем entities
                        entities = item.get('entities', [])
                        entity_list = []

                        for entity_str in entities:
                            try:
                                parts = entity_str.split('\t')
                                if len(parts) >= 3:
                                    type_and_pos = parts[1].split(maxsplit=1)
                                    if len(type_and_pos) >= 2:
                                        entity_type = type_and_pos[0]
                                        positions_str = type_and_pos[1]

                                        # Парсим позиции
                                        position_ranges = self.parse_entity_positions(positions_str)

                                        # Добавляем все диапазоны
                                        for start, end in position_ranges:
                                            entity_list.append((start, end, entity_type))
                            except (ValueError, IndexError):
                                continue

                        # УЛУЧШЕННОЕ выравнивание entities с токенами
                        # Используем более толерантный подход
                        for ent_start, ent_end, ent_type in entity_list:
                            entity_tokens = []

                            for idx, (tok_start, tok_end) in enumerate(token_positions):
                                # Проверяем различные типы пересечений
                                # 1. Токен полностью внутри entity
                                if tok_start >= ent_start and tok_end <= ent_end:
                                    entity_tokens.append(idx)
                                # 2. Entity начинается внутри токена
                                elif ent_start >= tok_start and ent_start < tok_end:
                                    entity_tokens.append(idx)
                                # 3. Entity заканчивается внутри токена
                                elif ent_end > tok_start and ent_end <= tok_end:
                                    entity_tokens.append(idx)
                                # 4. Токен полностью внутри entity (перекрытие)
                                elif tok_start <= ent_start and tok_end >= ent_end:
                                    entity_tokens.append(idx)

                            # Размечаем найденные токены
                            if entity_tokens:
                                # Сортируем на всякий случай
                                entity_tokens = sorted(set(entity_tokens))

                                # Используем более мягкую логику для вложенных entities
                                # Если токен уже размечен, проверяем приоритет
                                for i, idx in enumerate(entity_tokens):
                                    if i == 0:
                                        # Начало entity
                                        if tags[idx] == 'O':
                                            tags[idx] = f'B-{ent_type}'
                                        elif not tags[idx].endswith(ent_type):
                                            # Разрешаем перезапись только если текущий тег - O или другой тип
                                            # Для вложенных entities оставляем более специфичный тег
                                            pass
                                    else:
                                        # Продолжение entity
                                        if tags[idx] == 'O':
                                            tags[idx] = f'I-{ent_type}'
                                        elif tags[idx].startswith('B-'):
                                            # Если токен уже помечен как начало другой entity, не меняем
                                            pass

                        if tokens and tags and len(tokens) == len(tags):
                            # Фильтруем слишком длинные и короткие последовательности
                            if 1 < len(tokens) <= 200:
                                data.append((tokens, tags))
                            else:
                                skipped += 1
                        else:
                            skipped += 1

                    except json.JSONDecodeError as e:
                        if skipped < 5:
                            print(f"  Предупреждение: ошибка парсинга в строке {line_num}: {str(e)[:50]}")
                        skipped += 1
                        continue
                    except Exception as e:
                        if skipped < 5:
                            print(f"  Предупреждение: ошибка обработки строки {line_num}: {str(e)[:50]}")
                        skipped += 1
                        continue

            print(f"  ✓ Загружено {len(data)} предложений (пропущено: {skipped}/{total_lines})")

            # Статистика по тегам
            if data:
                tag_counts = Counter()
                for _, tags in data:
                    tag_counts.update(tags)
                entity_tags = {tag: count for tag, count in tag_counts.items() if tag != 'O'}
                if entity_tags:
                    print(f"  Найдено сущностей: {sum(entity_tags.values())} в {len(entity_tags)} категориях")
                    top_tags = sorted(entity_tags.items(), key=lambda x: x[1], reverse=True)[:5]
                    print(f"  Топ-5 категорий: {', '.join([f'{t}({c})' for t, c in top_tags])}")

        except Exception as e:
            print(f"  ✗ Ошибка при загрузке {filepath}: {e}")

        return data


class Vocabulary:
    """Улучшенный словарь с характерными признаками"""

    def __init__(self, min_freq: int = 1):
        self.token2idx = {"<PAD>": 0, "<UNK>": 1}
        self.tag2idx = {"<PAD>": 0}
        self.idx2token = {0: "<PAD>", 1: "<UNK>"}
        self.idx2tag = {0: "<PAD>"}
        self.min_freq = min_freq

        # Дополнительные признаки
        self.char2idx = {"<PAD>": 0, "<UNK>": 1}
        self.idx2char = {0: "<PAD>", 1: "<UNK>"}

    def build_vocab(self, data: List[Tuple[List[str], List[str]]]):
        """Построение словарей из данных"""
        token_counter = Counter()
        tag_counter = Counter()
        char_set = set()

        for tokens, tags in data:
            token_counter.update(tokens)
            tag_counter.update(tags)
            for token in tokens:
                char_set.update(token)

        # Добавляем токены
        for token, count in token_counter.items():
            if count >= self.min_freq and token not in self.token2idx:
                idx = len(self.token2idx)
                self.token2idx[token] = idx
                self.idx2token[idx] = token

        # Добавляем теги
        for tag in sorted(tag_counter.keys()):
            if tag not in self.tag2idx:
                idx = len(self.tag2idx)
                self.tag2idx[tag] = idx
                self.idx2tag[idx] = tag

        # Добавляем символы для char-level признаков
        for char in sorted(char_set):
            if char not in self.char2idx:
                idx = len(self.char2idx)
                self.char2idx[char] = idx
                self.idx2char[idx] = char

        print(f"Размер словаря токенов: {len(self.token2idx)}")
        print(f"Размер словаря тегов: {len(self.tag2idx)}")
        print(f"Размер словаря символов: {len(self.char2idx)}")
        print(f"Теги: {list(self.tag2idx.keys())}")


class NERDataset(Dataset):
    """Улучшенный Dataset с дополнительными признаками"""

    def __init__(self, data: List[Tuple[List[str], List[str]]], vocab: Vocabulary):
        self.data = data
        self.vocab = vocab

    def _get_char_ids(self, token: str, max_char_len: int = 20) -> List[int]:
        """Получение char-level представления токена"""
        char_ids = [self.vocab.char2idx.get(c, self.vocab.char2idx["<UNK>"])
                    for c in token[:max_char_len]]
        # Padding
        while len(char_ids) < max_char_len:
            char_ids.append(0)
        return char_ids

    def _get_capitalization_features(self, token: str) -> List[int]:
        """Признаки капитализации"""
        features = [
            int(token[0].isupper()) if token else 0,  # Первая заглавная
            int(token.isupper()),  # Все заглавные
            int(token.islower()),  # Все строчные
            int(any(c.isdigit() for c in token)),  # Содержит цифры
            int(any(not c.isalnum() for c in token)),  # Содержит спецсимволы
        ]
        return features

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        tokens, tags = self.data[idx]

        token_ids = [self.vocab.token2idx.get(t, self.vocab.token2idx["<UNK>"])
                     for t in tokens]
        tag_ids = [self.vocab.tag2idx[t] for t in tags]

        # Char-level признаки
        char_ids = [self._get_char_ids(t) for t in tokens]

        # Капитализация и другие признаки
        cap_features = [self._get_capitalization_features(t) for t in tokens]

        return (torch.tensor(token_ids),
                torch.tensor(tag_ids),
                torch.tensor(char_ids),
                torch.tensor(cap_features, dtype=torch.float),
                len(tokens))


def collate_fn(batch):
    """Функция для создания батчей с padding"""
    token_ids, tag_ids, char_ids, cap_features, lengths = zip(*batch)

    max_len = max(lengths)
    max_char_len = char_ids[0].shape[1]

    padded_tokens = []
    padded_tags = []
    padded_chars = []
    padded_caps = []
    masks = []

    for tokens, tags, chars, caps, length in zip(token_ids, tag_ids, char_ids, cap_features, lengths):
        padding_len = max_len - length

        padded_tokens.append(torch.cat([tokens, torch.zeros(padding_len, dtype=torch.long)]))
        padded_tags.append(torch.cat([tags, torch.zeros(padding_len, dtype=torch.long)]))

        # Padding для char_ids
        char_padding = torch.zeros(padding_len, max_char_len, dtype=torch.long)
        padded_chars.append(torch.cat([chars, char_padding]))

        # Padding для cap_features
        cap_padding = torch.zeros(padding_len, caps.shape[1])
        padded_caps.append(torch.cat([caps, cap_padding]))

        masks.append(torch.cat([torch.ones(length), torch.zeros(padding_len)]))

    return (torch.stack(padded_tokens),
            torch.stack(padded_tags),
            torch.stack(padded_chars),
            torch.stack(padded_caps),
            torch.stack(masks).bool(),
            torch.tensor(lengths))


# ============================================================================
# 2. УЛУЧШЕННАЯ МОДЕЛЬ BiLSTM-CRF
# ============================================================================

class CharCNN(nn.Module):
    """CNN для извлечения char-level признаков"""

    def __init__(self, num_chars: int, char_embedding_dim: int = 30,
                 num_filters: int = 30, kernel_sizes: List[int] = [3]):
        super(CharCNN, self).__init__()

        self.char_embedding = nn.Embedding(num_chars, char_embedding_dim, padding_idx=0)

        self.convs = nn.ModuleList([
            nn.Conv1d(char_embedding_dim, num_filters, k)
            for k in kernel_sizes
        ])

        self.output_dim = num_filters * len(kernel_sizes)

    def forward(self, char_ids):
        # char_ids: [batch, seq_len, max_char_len]
        batch_size, seq_len, max_char_len = char_ids.shape

        # Reshape для обработки
        char_ids = char_ids.view(-1, max_char_len)  # [batch*seq_len, max_char_len]
        char_embeds = self.char_embedding(char_ids)  # [batch*seq_len, max_char_len, char_emb_dim]
        char_embeds = char_embeds.transpose(1, 2)  # [batch*seq_len, char_emb_dim, max_char_len]

        # Применяем свертки
        conv_outputs = []
        for conv in self.convs:
            conv_out = torch.relu(conv(char_embeds))  # [batch*seq_len, num_filters, *]
            pooled = torch.max(conv_out, dim=2)[0]  # [batch*seq_len, num_filters]
            conv_outputs.append(pooled)

        char_features = torch.cat(conv_outputs, dim=1)  # [batch*seq_len, output_dim]
        char_features = char_features.view(batch_size, seq_len, -1)  # [batch, seq_len, output_dim]

        return char_features


class CRF(nn.Module):
    """Улучшенный CRF слой"""

    def __init__(self, num_tags: int):
        super(CRF, self).__init__()
        self.num_tags = num_tags
        self.transitions = nn.Parameter(torch.randn(num_tags, num_tags))

        # Запрещаем переходы в/из PAD
        self.transitions.data[:, 0] = -10000
        self.transitions.data[0, :] = -10000

    def forward(self, emissions, mask):
        return self._forward_alg(emissions, mask)

    def _forward_alg(self, emissions, mask):
        batch_size, seq_len, num_tags = emissions.shape
        alpha = emissions[:, 0]

        for i in range(1, seq_len):
            emit_score = emissions[:, i].unsqueeze(1)
            trans_score = self.transitions.unsqueeze(0)
            next_alpha = alpha.unsqueeze(2) + trans_score + emit_score
            next_alpha = torch.logsumexp(next_alpha, dim=1)
            alpha = torch.where(mask[:, i].unsqueeze(1), next_alpha, alpha)

        return torch.logsumexp(alpha, dim=1)

    def decode(self, emissions, mask):
        batch_size, seq_len, num_tags = emissions.shape
        score = emissions[:, 0]
        history = []

        for i in range(1, seq_len):
            emit_score = emissions[:, i].unsqueeze(1)
            trans_score = self.transitions.unsqueeze(0)
            next_score = score.unsqueeze(2) + trans_score + emit_score
            next_score, indices = next_score.max(dim=1)
            score = torch.where(mask[:, i].unsqueeze(1), next_score, score)
            history.append(indices)

        best_tags = []
        _, last_tag = score.max(dim=1)
        best_tags.append(last_tag)

        for i in range(len(history) - 1, -1, -1):
            last_tag = history[i].gather(1, last_tag.unsqueeze(1)).squeeze(1)
            best_tags.append(last_tag)

        best_tags.reverse()
        return torch.stack(best_tags, dim=1)


class ImprovedBiLSTM_CRF(nn.Module):
    """Улучшенная BiLSTM-CRF модель с дополнительными признаками"""

    def __init__(self, vocab_size: int, num_tags: int, num_chars: int,
                 embedding_dim: int = 200, char_embedding_dim: int = 30,
                 hidden_dim: int = 400, num_layers: int = 2,
                 dropout: float = 0.5, use_char_cnn: bool = True):
        super(ImprovedBiLSTM_CRF, self).__init__()

        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.use_char_cnn = use_char_cnn

        # Word embeddings
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)

        # Character-level CNN
        lstm_input_dim = embedding_dim + 5  # +5 для cap_features

        if use_char_cnn:
            self.char_cnn = CharCNN(num_chars, char_embedding_dim,
                                    num_filters=50, kernel_sizes=[3, 4, 5])
            lstm_input_dim += self.char_cnn.output_dim

        # BiLSTM
        self.lstm = nn.LSTM(lstm_input_dim, hidden_dim // 2,
                            num_layers=num_layers,
                            bidirectional=True,
                            batch_first=True,
                            dropout=dropout if num_layers > 1 else 0)

        # Projection layer
        self.hidden2tag = nn.Linear(hidden_dim, num_tags)

        # CRF
        self.crf = CRF(num_tags)

    def _get_lstm_features(self, tokens, char_ids, cap_features, mask):
        # Word embeddings
        word_embeds = self.embedding(tokens)
        word_embeds = self.dropout(word_embeds)

        # Объединяем признаки
        features = [word_embeds, cap_features]

        # Char-level признаки
        if self.use_char_cnn:
            char_features = self.char_cnn(char_ids)
            char_features = self.dropout(char_features)
            features.append(char_features)

        combined = torch.cat(features, dim=2)

        # BiLSTM
        lstm_out, _ = self.lstm(combined)
        lstm_out = self.dropout(lstm_out)

        # Projection
        emissions = self.hidden2tag(lstm_out)

        return emissions

    def forward(self, tokens, tags, char_ids, cap_features, mask):
        emissions = self._get_lstm_features(tokens, char_ids, cap_features, mask)
        forward_score = self.crf(emissions, mask)
        gold_score = self._score_sentence(emissions, tags, mask)
        loss = (forward_score - gold_score).mean()
        return loss

    def _score_sentence(self, emissions, tags, mask):
        batch_size, seq_len = tags.shape
        score = emissions[:, 0].gather(1, tags[:, 0].unsqueeze(1)).squeeze(1)

        for i in range(1, seq_len):
            emit_score = emissions[:, i].gather(1, tags[:, i].unsqueeze(1)).squeeze(1)
            trans_score = self.crf.transitions[tags[:, i], tags[:, i - 1]]
            next_score = emit_score + trans_score
            score = torch.where(mask[:, i], score + next_score, score)

        return score

    def predict(self, tokens, char_ids, cap_features, mask):
        emissions = self._get_lstm_features(tokens, char_ids, cap_features, mask)
        best_tags = self.crf.decode(emissions, mask)
        return best_tags


# ============================================================================
# 3. УЛУЧШЕННОЕ ОБУЧЕНИЕ
# ============================================================================

class NERTrainer:
    """Улучшенный тренер с дополнительными техниками"""

    def __init__(self, model, vocab, device='cpu'):
        self.model = model.to(device)
        self.vocab = vocab
        self.device = device
        self.optimizer = None
        self.scheduler = None

    def train(self, train_loader, dev_loader, epochs=15, lr=0.001,
              patience=3, use_scheduler=True):
        """Обучение с early stopping и learning rate scheduling"""

        self.optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)

        if use_scheduler:
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='max', factor=0.5, patience=2
            )

        best_f1 = 0
        patience_counter = 0

        for epoch in range(epochs):
            self.model.train()
            total_loss = 0

            pbar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{epochs}')
            for batch in pbar:
                tokens, tags, char_ids, cap_features, mask, lengths = batch

                tokens = tokens.to(self.device)
                tags = tags.to(self.device)
                char_ids = char_ids.to(self.device)
                cap_features = cap_features.to(self.device)
                mask = mask.to(self.device)

                self.optimizer.zero_grad()
                loss = self.model(tokens, tags, char_ids, cap_features, mask)
                loss.backward()

                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                self.optimizer.step()

                total_loss += loss.item()
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})

            avg_loss = total_loss / len(train_loader)
            dev_f1, dev_report = self.evaluate(dev_loader)

            print(f"\nEpoch {epoch + 1}/{epochs}")
            print(f"Train Loss: {avg_loss:.4f}")
            print(f"Dev F1: {dev_f1:.4f}")

            if use_scheduler:
                self.scheduler.step(dev_f1)

            if dev_f1 > best_f1:
                best_f1 = dev_f1
                patience_counter = 0
                print(f"✓ Новая лучшая модель! F1: {best_f1:.4f}")
                self.save_model('best_model.pt')
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping на эпохе {epoch + 1}")
                    break

            print("-" * 50)

        return best_f1

    def evaluate(self, data_loader):
        self.model.eval()
        all_predictions = []
        all_true_tags = []

        with torch.no_grad():
            for batch in data_loader:
                tokens, tags, char_ids, cap_features, mask, lengths = batch

                tokens = tokens.to(self.device)
                tags = tags.to(self.device)
                char_ids = char_ids.to(self.device)
                cap_features = cap_features.to(self.device)
                mask = mask.to(self.device)

                predictions = self.model.predict(tokens, char_ids, cap_features, mask)

                for pred, true, length in zip(predictions, tags, lengths):
                    pred_tags = pred[:length].cpu().numpy()
                    true_tags = true[:length].cpu().numpy()
                    all_predictions.extend(pred_tags)
                    all_true_tags.extend(true_tags)

        pred_labels = [self.vocab.idx2tag[idx] for idx in all_predictions]
        true_labels = [self.vocab.idx2tag[idx] for idx in all_true_tags]

        # Исключаем PAD из расчета метрик
        filtered_pred = [p for p, t in zip(pred_labels, true_labels) if t != '<PAD>']
        filtered_true = [t for t in true_labels if t != '<PAD>']

        f1 = f1_score(filtered_true, filtered_pred, average='weighted', zero_division=0)
        report = classification_report(filtered_true, filtered_pred, zero_division=0)

        return f1, report

    def save_model(self, path):
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'vocab_token2idx': self.vocab.token2idx,
            'vocab_tag2idx': self.vocab.tag2idx,
            'vocab_char2idx': self.vocab.char2idx,
            'vocab_idx2token': self.vocab.idx2token,
            'vocab_idx2tag': self.vocab.idx2tag,
            'vocab_idx2char': self.vocab.idx2char,
        }, path)

    def load_model(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])

        self.vocab.token2idx = checkpoint['vocab_token2idx']
        self.vocab.tag2idx = checkpoint['vocab_tag2idx']
        self.vocab.char2idx = checkpoint['vocab_char2idx']
        self.vocab.idx2token = checkpoint['vocab_idx2token']
        self.vocab.idx2tag = checkpoint['vocab_idx2tag']
        self.vocab.idx2char = checkpoint['vocab_idx2char']


class NERPredictor:
    """Улучшенный предсказатель"""

    def __init__(self, model_path: str, device='cpu'):
        self.device = device
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)

        self.vocab = Vocabulary()
        self.vocab.token2idx = checkpoint['vocab_token2idx']
        self.vocab.tag2idx = checkpoint['vocab_tag2idx']
        self.vocab.char2idx = checkpoint['vocab_char2idx']
        self.vocab.idx2token = checkpoint['vocab_idx2token']
        self.vocab.idx2tag = checkpoint['vocab_idx2tag']
        self.vocab.idx2char = checkpoint['vocab_idx2char']

        self.model = ImprovedBiLSTM_CRF(
            vocab_size=len(self.vocab.token2idx),
            num_tags=len(self.vocab.tag2idx),
            num_chars=len(self.vocab.char2idx),
            embedding_dim=200,
            hidden_dim=400,
            num_layers=2,
            dropout=0.5
        )

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(device)
        self.model.eval()

        self.tokenizer = ImprovedTokenizer()

    def _get_char_ids(self, token: str, max_char_len: int = 20) -> List[int]:
        char_ids = [self.vocab.char2idx.get(c, self.vocab.char2idx["<UNK>"])
                    for c in token[:max_char_len]]
        while len(char_ids) < max_char_len:
            char_ids.append(0)
        return char_ids

    def _get_cap_features(self, token: str) -> List[int]:
        return [
            int(token[0].isupper()) if token else 0,
            int(token.isupper()),
            int(token.islower()),
            int(any(c.isdigit() for c in token)),
            int(any(not c.isalnum() for c in token)),
        ]

    def predict(self, text: str) -> List[Tuple[str, str]]:
        token_data = self.tokenizer.tokenize(text)
        tokens = [t[0] for t in token_data]

        token_ids = [self.vocab.token2idx.get(t, self.vocab.token2idx["<UNK>"])
                     for t in tokens]
        char_ids = [self._get_char_ids(t) for t in tokens]
        cap_features = [self._get_cap_features(t) for t in tokens]

        token_tensor = torch.tensor([token_ids]).to(self.device)
        char_tensor = torch.tensor([char_ids]).to(self.device)
        cap_tensor = torch.tensor([cap_features], dtype=torch.float).to(self.device)
        mask = torch.ones(1, len(tokens), dtype=torch.bool).to(self.device)

        with torch.no_grad():
            predictions = self.model.predict(token_tensor, char_tensor, cap_tensor, mask)

        pred_tags = [self.vocab.idx2tag[idx] for idx in predictions[0].cpu().numpy()]
        return list(zip(tokens, pred_tags[:len(tokens)]))

    def predict_with_markup(self, text: str) -> str:
        predictions = self.predict(text)
        result = []
        current_entity = []
        current_tag = None

        for token, tag in predictions:
            if tag == 'O':
                if current_entity:
                    entity_text = ' '.join(current_entity)
                    result.append(f"[{entity_text}]({current_tag})")
                    current_entity = []
                    current_tag = None
                result.append(token)
            elif tag.startswith('B-'):
                if current_entity:
                    entity_text = ' '.join(current_entity)
                    result.append(f"[{entity_text}]({current_tag})")
                current_entity = [token]
                current_tag = tag[2:]
            elif tag.startswith('I-'):
                current_entity.append(token)

        if current_entity:
            entity_text = ' '.join(current_entity)
            result.append(f"[{entity_text}]({current_tag})")

        return ' '.join(result)


# ============================================================================
# ПРИМЕР ИСПОЛЬЗОВАНИЯ
# ============================================================================

if __name__ == "__main__":
    # Настройки
    BATCH_SIZE = 16  # Уменьшено для стабильности
    EPOCHS = 50
    LEARNING_RATE = 0.001
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    DATA_DIR = "./nerel_data"

    print(f"Используемое устройство: {DEVICE}")
    print("=" * 50)

    # 1. ЗАГРУЗКА И ПОДГОТОВКА ДАННЫХ
    print("\n1. ПОДГОТОВКА ДАННЫХ")
    print("-" * 50)

    loader = NERELDataLoader()

    train_path = f'{DATA_DIR}/train.jsonl'
    dev_path = f'{DATA_DIR}/dev.jsonl'
    test_path = f'{DATA_DIR}/test.jsonl'

    print(f"Поиск данных в: {DATA_DIR}")
    print(f"  train: {train_path}")
    print(f"  dev: {dev_path}")
    print(f"  test: {test_path}")
    print()

    if not os.path.exists(train_path):
        print("✗ КРИТИЧЕСКАЯ ОШИБКА: Файлы не найдены!")
        print(f"Пожалуйста, убедитесь что файлы train.jsonl, dev.jsonl, test.jsonl находятся в папке {DATA_DIR}")
        exit(1)

    train_data = loader.load_data(train_path)
    dev_data = loader.load_data(dev_path)
    test_data = loader.load_data(test_path)

    if not train_data:
        print("\n✗ КРИТИЧЕСКАЯ ОШИБКА: Не удалось загрузить данные!")
        exit(1)

    print(f"\n✓ Данные загружены:")
    print(f"  Train samples: {len(train_data)}")
    print(f"  Dev samples: {len(dev_data)}")
    print(f"  Test samples: {len(test_data)}")

    if train_data:
        print(f"\nПример данных:")
        tokens, tags = train_data[0]
        print(f"  Tokens ({len(tokens)}): {' '.join(tokens[:15])}{'...' if len(tokens) > 15 else ''}")
        print(f"  Tags ({len(tags)}): {' '.join(tags[:15])}{'...' if len(tags) > 15 else ''}")

        # Показываем примеры размеченных сущностей
        entities_found = [(t, tag) for t, tag in zip(tokens, tags) if tag != 'O']
        if entities_found:
            print(f"  Размеченные токены в первом примере: {entities_found[:10]}")

    # Строим словарь (min_freq=1 чтобы включить все токены, даже редкие имена)
    print("\nПостроение словаря...")
    vocab = Vocabulary(min_freq=1)
    vocab.build_vocab(train_data)

    # Создаем датасеты
    train_dataset = NERDataset(train_data, vocab)
    dev_dataset = NERDataset(dev_data, vocab)
    test_dataset = NERDataset(test_data, vocab)

    # Создаем загрузчики
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                              shuffle=True, collate_fn=collate_fn)
    dev_loader = DataLoader(dev_dataset, batch_size=BATCH_SIZE,
                            shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE,
                             shuffle=False, collate_fn=collate_fn)

    # 2. СОЗДАНИЕ И ОБУЧЕНИЕ МОДЕЛИ
    print("\n2. РЕАЛИЗАЦИЯ И ОБУЧЕНИЕ МОДЕЛИ")
    print("-" * 50)

    model = ImprovedBiLSTM_CRF(
        vocab_size=len(vocab.token2idx),
        num_tags=len(vocab.tag2idx),
        num_chars=len(vocab.char2idx),
        embedding_dim=200,  # Увеличено
        char_embedding_dim=30,
        hidden_dim=400,  # Увеличено
        num_layers=2,
        dropout=0.5,
        use_char_cnn=True
    )

    print(f"Параметры модели: {sum(p.numel() for p in model.parameters()):,}")

    trainer = NERTrainer(model, vocab, device=DEVICE)

    print("\nНачинаем обучение...")
    best_f1 = trainer.train(train_loader, dev_loader,
                            epochs=EPOCHS, lr=LEARNING_RATE,
                            patience=3, use_scheduler=True)

    # 3. ОЦЕНКА РЕЗУЛЬТАТОВ
    print("\n3. ОЦЕНКА РЕЗУЛЬТАТОВ")
    print("-" * 50)

    if os.path.exists('best_model.pt'):
        print("Загрузка лучшей модели...")
        trainer.load_model('best_model.pt')

        print("Оценка на тестовом наборе...")
        test_f1, test_report = trainer.evaluate(test_loader)

        print(f"\n{'=' * 50}")
        print(f"ИТОГОВЫЕ РЕЗУЛЬТАТЫ")
        print(f"{'=' * 50}")
        print(f"Best Dev F1: {best_f1:.4f}")
        print(f"Test F1 Score: {test_f1:.4f}")
        print(f"\nDetailed Classification Report:")
        print(test_report)
    else:
        print("⚠ Модель не была сохранена")

    # 4. ПРИМЕРЫ ПРЕДСКАЗАНИЙ
    print("\n4. ПРИМЕРЫ ПРЕДСКАЗАНИЙ")
    print("-" * 50)

    if os.path.exists('best_model.pt'):
        predictor = NERPredictor('best_model.pt', device=DEVICE)

        test_texts = [
            "Владимир Путин встретился с президентом Франции в Москве",
            "Компания Apple представила новый iPhone в Калифорнии",
            "Сергей Иванов работает в Сбербанке с 2015 года",
            "В центре Москвы открылся новый офис Google",
            "Профессор Петров выступит на конференции в МГУ"
        ]

        for text in test_texts:
            print(f"\nТекст: {text}")
            print(f"Разметка: {predictor.predict_with_markup(text)}")

            # Детальный вывод
            predictions = predictor.predict(text)
            entities = [(tok, tag) for tok, tag in predictions if tag != 'O']
            if entities:
                print(f"Найденные сущности: {entities}")
    else:
        print("⚠ Пропускаем примеры - модель не найдена")

    print("\n" + "=" * 50)
    print("✓ Готово! Модель сохранена в best_model.pt")
    print(f"\nУлучшения по сравнению с базовой версией:")
    print("  • Улучшенная токенизация с обработкой пунктуации")
    print("  • Character-level CNN для извлечения морфологических признаков")
    print("  • Дополнительные признаки капитализации")
    print("  • Увеличенная размерность эмбеддингов и скрытых слоев")
    print("  • Learning rate scheduling и early stopping")
    print("  • Более точное выравнивание entities с токенами")
    print("=" * 50)