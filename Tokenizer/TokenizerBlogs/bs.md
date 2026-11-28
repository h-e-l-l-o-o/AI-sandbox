# Tokenization (Part 2)

  

### Now finally back to Tokenization:

so again tokenization is the process of turning words, letters and symbols into numbers that the computer can understand and we do it to limit our vocabulary size to be realistic and finite, and to increase or get more out of our context window

  

  

and so our AI algorithm can process the input data (it understands numbers not words)

  

  

  

### Tokenization types

  

  

  

input = hi my name is Abdalrahman and i like making stuff

  

  

  

  

-  ***character based tokenization***:

  

  

in this approach we would have a dictionary of encoded charters (tokenized characters) we would completely ignore words and sentences and our algorithm will process input letter by letter

  

  

  

***example***

  

  

//length of 27 only representing all letters in English from 1 to 26 and 27 is " "

  

  

vocab = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, ...., 27]

  

  

tokenized_string = [ 8, 9, 27, 13, 25, 27, 14, 1, 13, 5, 27, 9, 19, 27, 1, 2, 4, 1, 12, 18, 1, 8, 13, 1, 14, 27, 1, 14, 4, 27, 9, 27, 12, 9, 11, 5, 27, 13, 1, 11, 9, 14, 7, 27, 19, 20, 21, 6, 6 ]

  

  

  

***this approach sucks*** it has very very small vocabulary that can represent all words ever but the context window will be filled with tokens that contain very little meaning this approach is generally bad even if you had an infinite context window due to how little meaning each token would hold

  

  

  

-  ***word tokenization***:

  

  

in this approach we would encode each word into its own token meaning our AI can process our input word but word

  

  

  

***example***

  

  

//length of more than a ***million*** only representing all words in the English language

  

  

vocab = [1,2 , 3, 4......1 000 000]

  

  

tokenized_string = [ 1, 3, 4, 2, 5, 6, 7, 8, 10, 11]

  

  

  

***this approach also sucks*** as we can see our tokenized input is a lot smaller in sizes and holds way more meaning than character based tokenization but this has at least 2 major issues that i can think off

  

  

1 - infinite vocabulary size

  

  

2 - typos can make the token lose all if its meaning

  

  

  

-  ***sub-word tokenization***:

  

  

its like the middle ground between the two and tries to take the best out of both basically how it works is

instead of tokenizing whole words or letters we would be breaking the words apart into character chunks and tokenizeing them for example the word ***strongest*** would be broken down into 2 tokens ***strong*** and ***est***

  

  

  

***example***

  

  

//length of a 100 000

  

  

vocab = [1,2 , 3, 4......100 000]

  

  

tokenized_string = [432, 125, 843, 42, 3102, 5412, 8921, 12, 75, 1104, 2341, 4553]

  

  

  

***this works well*** as we can see the vocabulary size is not insane and the context window is being used very efficiently also this can handle typos very well because we are breaking words down into smaller chunks so this approach works good and its infact the ***industry standard***

  
  
  

### okay the lets build our own sub word tokenizer from scratch using python and BPE(byte pair encoding )

  

### what is Byte Pair Encoding (BPE) and how does it work

its an algorithm that iterates over a sequence and replaces the most common pair/sub sequence in the main sequence by a new token that didnt exist in the original sequence

  

for example (this was directly taken out of the wiki page https://en.wikipedia.org/wiki/Byte-pair_encoding)

  

```

Suppose the data to be encoded is:

  

aaabdaaabac

  

The byte pair "aa" occurs most often, so it will be replaced by a byte that is not used in the data, such as "Z". Now there is the following data and replacement table:

  

ZabdZabac

Z=aa

  

Then the process is repeated with byte pair "ab", replacing it with "Y":

  

ZYdZYac

Y=ab

Z=aa

  

The only literal byte pair left occurs only once, and the encoding might stop here. Alternatively, the process could continue with [recursive](https://en.wikipedia.org/wiki/Recursion "Recursion") byte-pair encoding, replacing "ZY" with "X":

  

XdXac

X=ZY

Y=ab

Z=aa

  

This data cannot be compressed further by byte-pair encoding because there are no pairs of bytes that occur more than once.

  

To decompress the data, simply perform the replacements in the reverse order.

```

  
  
  

### implementing our own tokenizer 

  - ***1-*** we need a block of text to train  our tokenizer it can be anything from anywhere 
  - we need to encode the text to their utf-8 byte counter parts due to:
	  - for ease of handling and use 
	  - no OOV (out of vocabulary) issues  (this will make more sense in a  bit) 
	  - can handle every language (we will delve into this more in part 3) 
	
***you also may ask yourself why have a tokenizer instead of feeding our LLMs utf-8 encoded bytes?*** : well the reason is as we previously discussed in part one  each byte holds very little information they're almost the same as letters, so having an LLMs train on none tokenized bytes only is like having an LLMs with only letters as it vocabulary bytes like letters hold very little information and will pollute our context window and destroy the preference of our model due to how little meaning they hold  we need something that is way more dense in info 
	
```
#our raw text input
training_text  =  """"""

#we convert the raw text input into a list of bytes
tokens  =  list(training_text.encode('utf-8'))
#we copy over our list to track changes
new_tokens  =  tokens.copy()
```

- ***2 -*** now with the way BPE works we need a function that finds the most common sequence in our list 

```
# params
# sequence_length: the length of the sequence's that our function will process
# tokens_list: the list that we will find the most common token sequences in
def  find_token_sequence_freq(sequence_length, tokens_list):

	formatted_dic  = {}
	i  =  0


	# we do len - seq_len + 1 to stop at the last valid index.
	# for [1, 2, 3, 4] with sequence_length = 2:
	# 4 - 2 + 1 = 3 while i < 3 runs for i = 0, 1, 2:
	# i = 0 = [1, 2], i = 1 = [2, 3], i = 2 = [3, 4].
	# without - sequence_length i would reach 3 and slice [4] which is not a sequence
	# without + 1 the loop would stop at i = 1, missing the final sequence [3, 4]
	while  i  <  len(tokens_list) -  sequence_length  +  1:
		raw_slice  =  tokens_list[i : i  +  sequence_length]
		# we make it into an immutable tuple so it can be accepted as a key (keys must be immutable)
		sequence  =  tuple(raw_slice)
		formatted_dic[sequence] =  formatted_dic.get(sequence, 0) +  1
		i  +=  1
  
	return  formatted_dic
```

 great this function goes through our tokens and returns a hash map of how frequently sequences inside of our tokens appear lets test it out !


```
seq_data  =  find_token_sequence_freq(2, tokens)
sorted_seq_data  =  dict(sorted(seq_data.items(), key=lambda  item: item[1], reverse=True))
print(sorted_seq_data)

output: {(32, 32): 1270, (10, 32): 220, (105, 110): 202, (101, 32): 187, (114, 101): 162, (32, 116): 151, (115, 32): 148, (110, 32): 135, (111, 114): 128, (101, 114): 122, (116, 104): 117, (10, 10): 113...}
```
  
as we can see the pair 32, 32 which is (" ", " ") appears 1270 times in our text!


- ***3 -*** okay so now we can find the frequency of the sequences inside our input now we need to replace the most frequent sequence with a new token like BPE requires (remember replacing aa with a z)

```
# params
# the list of token that the sequence will be replaced in
# target_seq the target sequence that will be replaced
# new_token the new token that will replace the sequence
# sequence_length the length of the sequence's that our function will process

def  replace_sequence_with_token(tokens_list, target_seq, new_token, sequence_length):

	# the new updated array with the new token
	new_tokens  = []
	# we turn the tuple into a list
	target_seq  =  list(target_seq)
	  
	# loop through tokens list once
	i  =  0

	while  i  <  len(tokens_list):
		# get current token sequence
		current_seq  =  tokens_list[i: i  +  sequence_length]

		if  current_seq  ==  target_seq:
		new_tokens.append(new_token)
		# we jump past the whole sequence
		i  +=  sequence_length
		else:
		new_tokens.append(tokens_list[i])
		i  +=  1
	return  new_tokens
```


great now we can find the most frequent sequence and replace it! lets test it out 

```
for  i  in  range(10):
	token_freq  =  find_token_sequence_freq(2, new_tokens)
	top_pair  =  max(token_freq, key=token_freq.get)
	# make a new token
	new_token_id  =  i  +  256
	# replace top pair with new token
	new_tokens  =  replace_sequence_with_token(new_tokens, top_pair, new_token_id, 2)
	print(top_pair, new_token_id)
    

print(len(tokens))
print(len(new_tokens))
print(f'{len(tokens) /  len(new_tokens)}x improvement')

output: 
(32, 32): 256
(256, 256) 257
(10, 257) 258
(105, 110) 259
(101, 32) 260
(114, 101) 261
(115, 32) 262
(111, 114) 263
(258, 257) 264
(101, 114) 265
12180
9792
1.2438725490196079x improvement
```

Great its working! we are successfully tokenizing our string !
 as we can see by the output on the left is our old token sequence and on the right is the new token that 
 represents it  
  
  we also see we manage to compress our tokens from 12180 to 9792 in just 10 rounds!

now after compressing our data and training our encoder we need a reliable way to encode and decode the data using our tokenizer !



- ***4 -*** lets start with the decode function where we feed it our tokens and it returns the decoded string

but before we start our decode function we first need a vocabulary that is a hash map between our new tokens and bytes !

```
# a map of token ids to raw bytes example 257: [32 32 32 32], 256: [32, 32], ..32: 32
vocab  = {i: bytes([i]) for  i  in  range(256)}

for  i  in  range(10):
	token_freq  =  find_token_sequence_freq(seq_len, new_tokens)
	top_pair  =  max(token_freq, key=token_freq.get)
	# make a new token we do plus 256 because these token spots are reserved for normal bytes
	new_token_id  =  i  +  256
	# concatenate the byte sequences of all tokens in top_pair
	# basically how this works is we have token id 257 = [vocab[256], vocab[256]]
	# 257 = [32, 32], [32, 32]
	vocab[new_token_id] =  b"".join(vocab[t] for  t  in  top_pair)
	# replace top pair with new token
	new_tokens  =  replace_sequence_with_token(new_tokens, top_pair, new_token_id, seq_len)
	print(top_pair, new_token_id)



print(len(tokens))
print(len(new_tokens))
print(f'{len(tokens) /  len(new_tokens)}x improvement')
```

great now we have a dictionary that has a record of our new tokens and their values in bytes!
so now all we have to do is use this vocabulary dictionary to get the byte values !


```
#params
# tokens_to_decode a list of tokens are meant to be decoded
# vocab our vocabulary that we will use to decode the tokes/symbols into bytes then string
def  decode_token_utf_8(tokens_to_decode, vocab):
	# we get our bytes into one big sequence so we can decode them as one string
	byte_seq  = []

	for  token  in  tokens_to_decode:
		# we use our dic to convert from our new token ids to normal bytes
		byte_seq.append(vocab[token])
		# we join the bytes into a byte string and decode them
		# we do error replace in case we get a none utf-8 byte
		# sometimes AI models predict tokens in a bad matter and they predict something like 128 which is
		# in compatible with utf-8
	return  b"".join(byte_seq).decode('utf-8', errors='replace')
```

as you can see above sometimes the user inputs none utf-8 compatible bytes or the model has an issue predicting the correct byte sequence so instead of erroring out we replace it with the byte unknown symbol 
later on when our model is training we can directly pass the bytes to the llm when theyre not in our vocab so the model can still gather context from them instead of just an unknown character this will boost our model by a lot  

now lets test it out 

```
for  i  in  range(10):
	token_freq  =  find_token_sequence_freq(seq_len, new_tokens)

    if not token_freq:
        break

	top_pair  =  max(token_freq, key=token_freq.get)
	# make a new token we do plus 256 because these token spots are reserved for normal bytes
	new_token_id  =  i  +  256
	# concatenate the byte sequences of all tokens in top_pair
	# basically how this works is we have token id 258 = [vocab[257], vocab[257]]
	# 258 = [32, 32], [32, 32]
	vocab[new_token_id] =  b"".join(vocab[t] for  t  in  top_pair)
	# replace top pair with new token
	new_tokens  =  replace_sequence_with_token(new_tokens, top_pair, new_token_id, seq_len)
	print(top_pair, new_token_id)


print(len(tokens))
print(len(new_tokens))
print(f'{len(tokens) /  len(new_tokens)}x improvement')
print(decode_token_utf_8([257, 265], vocab))


output is: 
(32, 32) 256
(256, 256) 257
(10, 257) 258
(105, 110) 259
(101, 32) 260
(114, 101) 261
(115, 32) 262
(111, 114) 263
(258, 257) 264
(101, 114) 265
12180
9792
1.2438725490196079x improvement
    er   
```

worked great the 257 is 256 256 which is [' ', ' '], [' ', ' '] and 265 is [101, 114] is er




- ***5 -*** now we do the encode function!

so for our tokenizer to encode our data we first need to record all the token mergers in a dictionary and use that dictionary to encode our data  here's the basic  workflow of it

merges = 
(32, 32): 256 -- this is the bottom with index 0
(256, 256): 257 -- this is the top with index 1
....


we need to record our merges and loop  through them and apply them to our string 
so our encode function must 

loop through merges 
if our sequence exists in merges we need to apply the merge 

we will loop through our merges dictionary check if the sequences are in our input string and if theyre perform the merger we will do this for every element inside our merges dictionary from  from ***from bottom up*** because if we dont it wont !

the reason is lets say we have input [32, 32, 32, 32]

if we start from the top the first merger will get ignored because we dont have [256, 256]
then we go to the other index and merge our input would be [256, 256] then we would stop
which is wrong we need to start from the bottom our [32, 32, 32, 32] would be merged into [256, 256] then
our [256, 256] would be merged into [257]

okay now lets implement this  

```
# a list of our merges
merges  = {}  

for  i  in  range(10):
	token_freq  =  find_token_sequence_freq(seq_len, new_tokens)
	top_pair  =  max(token_freq, key=token_freq.get)
	# make a new token we do plus 256 because these token spots are reserved for normal bytes
	new_token_id  =  i  +  256
	# concatenate the byte sequences of all tokens in top_pair
	# basically how this works is we have token id 258 = [vocab[257], vocab[257]]
	# 258 = [32, 32], [32, 32]
	vocab[new_token_id] =  b"".join(vocab[t] for  t  in  top_pair)
	# record the merger
	merges[top_pair] =  new_token_id
	# replace top pair with new token
	new_tokens  =  replace_sequence_with_token(new_tokens, top_pair, new_token_id, seq_len)
```
as you can see above we save our merges in the merges dictionary 

now for the encode function

```
# we turn the text into bytes
# we loop through our bytes to find a sequence that exists in the merges table
# we replace the seq with the new token id for example 32 32 is 256
# then we keep doing it until theyre no more merges exp now we have 256 and 256 which can be 257 and so on

def  encode_token_utf_8(text, merges, sequence_length):
	tokens  =  list(text.encode("utf-8"))

	for  target_seq, new_token  in  merges.items():
	# re use our old function so we can replace our sequences with the new tokens
	tokens  =  replace_sequence_with_token(tokens, target_seq, new_token, sequence_length)

	return  tokens
```


great now lets test it out !



```
for  i  in  range(10):
	token_freq  =  find_token_sequence_freq(seq_len, new_tokens)
	top_pair  =  max(token_freq, key=token_freq.get)
	# make a new token we do plus 256 because these token spots are reserved for normal bytes
	new_token_id  =  i  +  256
	# concatenate the byte sequences of all tokens in top_pair
	# basically how this works is we have token id 258 = [vocab[257], vocab[257]]
	# 258 = [32, 32], [32, 32]
	vocab[new_token_id] =  b"".join(vocab[t] for  t  in  top_pair)
	# record the merger
	merges[top_pair] =  new_token_id
	# replace top pair with new token
	new_tokens  =  replace_sequence_with_token(new_tokens, top_pair, new_token_id, seq_len)

  
  

text  =  "hello world   "
text_e  =  encode_token_utf_8(text, merges, seq_len)
text_d  =  decode_token_utf_8(text_e, vocab)

print(text_e)
print(text_d)

output:[104, 101, 108, 108, 111, 32, 119, 263, 108, 100, 257]
hello world    
```

Perfect ! we can train our tokenizer now and decode and encode strings !


now lets put it all together

```
# a map of token ids to raw bytes example 257: [32 32 32 32], 256: [32, 32]
vocab  = {i: bytes([i]) for  i  in  range(256)}
#how big should our vocab be
max_vocab_size  =  50000
merge_numbers  =  max_vocab_size  -  256
# a list of our merges
merges  = {}
seq_len  =  2

for  i  in  range(merge_numbers):
	token_freq  =  find_token_sequence_freq(seq_len, new_tokens)		
	
	if not token_freq:
    	break

    top_pair = max(token_freq, key=token_freq.get)

    if token_freq[top_pair] < 2:
        print(f'no more useful merges after {i}')
        break

	# make a new token we do plus 256 because these token spots are reserved for normal bytes
	new_token_id  =  i  +  256
	# concatenate the byte sequences of all tokens in top_pair
	# basically how this works is we have token id 258 = [vocab[257], vocab[257]]
	# 258 = [[32, 32], [32, 32]]
	vocab[new_token_id] =  b"".join(vocab[t] for  t  in  top_pair)
	# record the merger
	merges[top_pair] =  new_token_id
	# replace top pair with new token
	new_tokens  =  replace_sequence_with_token(new_tokens, top_pair, new_token_id, seq_len)


text  =  "hello world   "
text_e  =  encode_token_utf_8(text, merges, seq_len)
text_d  =  decode_token_utf_8(text_e, vocab)

print(text_e)
print(text_d)
``` 

great now stay tuned for next time where we make this production ready we will optimize it add regex handling for special cases  store merges and vocab after training add bytes fall back so data never gets wasted and also add special custom characters like system prompt start and end user prompt start and end end of sentence and etc!


 



