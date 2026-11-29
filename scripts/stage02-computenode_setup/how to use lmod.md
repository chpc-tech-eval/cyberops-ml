`module avail` 	Lists all modules that are available to the user.

`module list` 	Lists all modules that are loaded by the user.

`module load <module_name>`	Loads a module to the user's environment.

`module unload <module_name>` 	Removes a loaded module from the user's environment.

Lmod Shorthands:

`ml` 	                Same as `module list`

`ml avail` 	            Same as `module avail`

`ml <module_name>` 	    Same as `module load <module_name>`

`ml -<module_name>` 	Same as `module unload <module_name>`

`ml foo`              	Same as `module load foo`

`ml foo -bar `	        Same as `module load foo` and `module unload bar`
